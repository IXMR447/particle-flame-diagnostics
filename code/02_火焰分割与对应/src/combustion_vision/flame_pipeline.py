import csv
import json
import os
from dataclasses import replace

import cv2
import numpy as np

from .config import FLAME, PROJECT, SEGMENTATION
from .flame_utils import compute_flow, estimate_background, load_gt_masks, sam_segment_box, segment_flame_rim, segment_gray_kmeans
from .io_utils import dataset_label, imread_unicode, imwrite_unicode, list_images, next_run_dir, resolve_image_dir
from .mask_utils import centroid_of, connected_regions, remove_small_regions
from .models import load_sam_predictor
from .run_metadata import save_run_metadata


FLAME_COLOR = (0, 0, 255)
PARTICLE_COLOR = (255, 0, 0)


def _load_upstream_masks(path):
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Upstream particle masks not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    # 兼容两种顶层结构：{frame: [instances]} 或 {"frames": {frame: [instances]}}
    if isinstance(data, dict) and "frames" in data:
        data = data["frames"]
    return data


def _load_particles_upstream(upstream, filename, predictor, h, w, seg_cfg):
    """从上一个项目的检测框重建颗粒输入，并在这里用 SAM 精修 mask（与原管线一致）。

    上一个项目只提供「哪个颗粒 + 稳定 track_id + 检测框」，颗粒 mask 仍由本地的
    SAM 精修得到（和原来的 YOLO+SAM 一样，只是检测框来源从本地 YOLO 换成上游）。
    返回 (splash_masks, splash_ids, splash_centroids, solid_union, particle_union)。
    splash_ids 为上一个项目分配的稳定 track_id，火焰据此继承同一 ID。
    """
    instances = upstream.get(filename, [])
    splash_masks = []
    splash_ids = []
    splash_centroids = []
    solid_union = np.zeros((h, w), dtype=np.uint8)
    particle_union = np.zeros((h, w), dtype=np.uint8)

    for inst in instances:
        poly = inst.get("polygon")
        if not poly or len(poly) < 3:
            continue
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        box = (min(xs), min(ys), max(xs), max(ys))
        mask = sam_segment_box(predictor, box, w, h, seg_cfg.min_area)
        if mask is None or not mask.any():
            continue
        class_name = str(inst.get("class_name", inst.get("class", "")))
        particle_union = np.maximum(particle_union, mask)
        if class_name == seg_cfg.upstream_splash_class:
            splash_masks.append(mask)
            splash_ids.append(int(inst.get("track_id", -1)))
            splash_centroids.append(centroid_of(mask) or (0.0, 0.0))
        elif class_name == seg_cfg.upstream_main_class:
            solid_union = np.maximum(solid_union, mask)

    return splash_masks, splash_ids, splash_centroids, solid_union, particle_union


def _segment_flame_with_gt(gt_mask, predictor, width, height, seg_cfg):
    ys, xs = np.where(gt_mask > 0)
    if len(xs) == 0:
        return np.zeros((height, width), dtype=np.uint8)
    box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    mask_low = cv2.resize(gt_mask.astype(np.float32), (256, 256), interpolation=cv2.INTER_LINEAR)
    mask_logits = np.log(np.clip(mask_low, 1e-6, 1.0))
    mask = sam_segment_box(
        predictor,
        box,
        width,
        height,
        seg_cfg.min_area,
        mask_input=mask_logits[None, :, :],
    )
    return np.zeros((height, width), dtype=np.uint8) if mask is None else mask


def _closure_score(contour, rim_bin, h, w, n_angles=24):
    m = cv2.moments(contour)
    if m["m00"] == 0:
        return 0.0
    cx = m["m10"] / m["m00"]
    cy = m["m01"] / m["m00"]
    pts = contour.reshape(-1, 2)
    if len(pts) < 3:
        return 0.0
    max_r = float(np.max(np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)))
    if max_r < 5:
        return 0.0
    hits = 0
    for a in np.linspace(0, 2 * np.pi, n_angles, endpoint=False):
        dx, dy = np.cos(a), np.sin(a)
        for r in np.linspace(3, max_r, 24):
            x = int(cx + r * dx)
            y = int(cy + r * dy)
            if 0 <= x < w and 0 <= y < h and rim_bin[y, x] > 0:
                hits += 1
                break
    return hits / n_angles


def _component_distance(contour, splash_union):
    h, w = splash_union.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
    dist_map = cv2.distanceTransform((splash_union == 0).astype(np.uint8), cv2.DIST_L2, 5)
    return float(dist_map[mask > 0].min())


def _segment_flame_closed_region(gray_raw, particle_union, splash_union, flame_cfg):
    h, w = gray_raw.shape[:2]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (flame_cfg.rim_kernel, flame_cfg.rim_kernel))
    rim_resp = cv2.morphologyEx(gray_raw, cv2.MORPH_TOPHAT, kernel)
    _, rim_bin = cv2.threshold(rim_resp, flame_cfg.rim_thresh, 255, cv2.THRESH_BINARY)
    rim_bin[particle_union > 0] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (flame_cfg.close_kernel, flame_cfg.close_kernel))
    rim_closed = cv2.morphologyEx(rim_bin, cv2.MORPH_CLOSE, kernel, iterations=flame_cfg.close_iter)

    contours, _ = cv2.findContours(rim_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    search_radius = float(flame_cfg.assign_dist)
    particle_centroid = None
    if splash_union.any():
        p_area = int(splash_union.sum())
        p_radius = float(np.sqrt(p_area / np.pi))
        search_radius = max(float(flame_cfg.assign_dist) * 0.5, flame_cfg.particle_search_k * p_radius)
        py, px = np.where(splash_union > 0)
        particle_centroid = (float(px.mean()), float(py.mean()))

    flame_region = np.zeros((h, w), dtype=np.uint8)
    components = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < flame_cfg.min_region_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        if aspect > flame_cfg.max_aspect:
            continue
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / max(1.0, perimeter * perimeter)
        if circularity < flame_cfg.min_circularity:
            continue
        dist = _component_distance(contour, splash_union) if splash_union.any() else float('inf')
        if dist > search_radius:
            continue
        if particle_centroid is not None:
            inside = cv2.pointPolygonTest(contour, particle_centroid, False) >= 0
            if not inside and dist > 0.5 * search_radius:
                continue
        # 远离颗粒时提高闭合度阈值，抑制空白区域误判：
        # 贴颗粒用基础阈值，越远要求闭合越强；无颗粒时 dist=inf 已被上面的距离过滤拒绝。
        closure_thresh = flame_cfg.min_closure_score + flame_cfg.far_closure_penalty * min(1.0, dist / max(1.0, search_radius))
        cs = _closure_score(contour, rim_bin, h, w, flame_cfg.closure_n_angles)
        if cs < closure_thresh:
            continue
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(m, [contour], -1, 1, cv2.FILLED)
        flame_region = np.maximum(flame_region, m)
        components.append((contour, area, dist, cs))

    return flame_region, components, rim_resp, rim_bin, rim_closed


def _segment_flame_near_particles(gray_raw, splash_masks, particle_union, mag, predictor, seg_cfg, flame_cfg, use_sam=True, cover_anchors=True):
    h, w = gray_raw.shape[:2]
    if not splash_masks:
        return np.zeros((h, w), dtype=np.uint8), None

    splash_union = np.zeros((h, w), dtype=np.uint8)
    for particle_mask in splash_masks:
        splash_union = np.maximum(splash_union, particle_mask)

    flame_region, components, rim, rim_bin, rim_closed = _segment_flame_closed_region(
        gray_raw, particle_union, splash_union, flame_cfg
    )
    debug = {"rim": rim, "rim_bin": rim_bin, "rim_closed": rim_closed, "components": components, "candidate": flame_region}

    if not flame_region.any():
        return np.zeros((h, w), dtype=np.uint8), debug

    # 光流验证：在亮边（火焰前锋）上验证运动，而不是整个填充区域
    if mag is not None:
        rim_in_candidate = (rim_bin > 0) & (flame_region > 0)
        if rim_in_candidate.any():
            candidate_flow = mag[rim_in_candidate]
            moving_ratio = float(np.mean(candidate_flow > flame_cfg.flow_validate_thresh))
            if moving_ratio < flame_cfg.min_moving_ratio:
                return np.zeros((h, w), dtype=np.uint8), debug

    if not use_sam:
        return flame_region, debug

    ys, xs = np.where(flame_region > 0)
    box = (
        max(0, int(xs.min()) - flame_cfg.left_margin),
        max(0, int(ys.min()) - flame_cfg.up_margin),
        min(w, int(xs.max()) + flame_cfg.right_margin),
        min(h, int(ys.max()) + flame_cfg.up_margin),
    )
    mask_low = cv2.resize(flame_region.astype(np.float32), (256, 256), interpolation=cv2.INTER_LINEAR)
    mask_logits = np.log(np.clip(mask_low, 1e-6, 1.0))
    mask = sam_segment_box(predictor, box, w, h, seg_cfg.min_area, mask_input=mask_logits[None, :, :])
    if mask is None:
        flame = flame_region
    else:
        # 候选保证闭合；SAM 里「与候选连通、且离颗粒不超过限制」的连通域补上膨胀尾端
        particle_dist = cv2.distanceTransform((splash_union == 0).astype(np.uint8), cv2.DIST_L2, 5)
        cand_max_d = float(particle_dist[flame_region > 0].max()) if flame_region.any() else float(flame_cfg.assign_dist)
        max_flame_dist = cand_max_d * flame_cfg.flame_dist_margin
        flame = flame_region.copy()
        num, labels, _, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        for c in range(1, num):
            comp = (labels == c).astype(np.uint8)
            if int((comp & flame_region).sum()) > 0:
                comp_limited = comp & (particle_dist <= max_flame_dist)
                flame = np.maximum(flame, comp_limited)

    # 填实火焰内部孔洞，并覆盖颗粒（火焰应包住颗粒）。
    # 只填「小于火焰本身若干倍」的孔洞：大孔洞其实是「细边围住的大片非火焰区域」，
    # 若整块填掉会把空白区域误判成火焰（如组2大片错误分割）。
    if flame.any():
        flooded = flame.copy()
        ffmask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(flooded, ffmask, (0, 0), 255)
        holes = (flooded == 0).astype(np.uint8)
        flame_area = int(flame.sum())
        num, hlab, hstats, _ = cv2.connectedComponentsWithStats(holes, 8)
        for c in range(1, num):
            if int(hstats[c, cv2.CC_STAT_AREA]) > 3 * flame_area:
                holes[hlab == c] = 0
        flame = np.maximum(flame, holes)
        if cover_anchors:
            for particle_mask in splash_masks:
                flame = np.maximum(flame, (particle_mask > 0).astype(np.uint8))
    return flame, debug


def _warp_mask_with_flow(mask, flow):
    """Propagate a binary mask from the previous frame to the current frame."""
    if flow is None or mask.shape != flow.shape[:2] or not np.isfinite(flow).all():
        return mask.copy()
    h, w = mask.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    warped = cv2.remap(
        mask.astype(np.uint8),
        grid_x - flow[..., 0].astype(np.float32),
        grid_y - flow[..., 1].astype(np.float32),
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return (warped > 0).astype(np.uint8)


def _expansion_grow(flame_radii, k=3, min_grow=5.0, margin=2.0):
    """由最近若干帧的火焰等效半径历史，估算单帧扩张速度(px/帧)。

    返回允许的最大扩张量 max_grow：历史扩张速度 × margin，至少 min_grow。
    历史不足时返回 None(不限幅)。
    """
    radii = [r for r in flame_radii if r and r > 0]
    if len(radii) < 2:
        return None
    diffs = [radii[i] - radii[i - 1] for i in range(1, len(radii))]
    pos = [d for d in diffs[-k:] if d > 0]
    dR = float(np.median(pos)) if pos else 0.0
    return max(min_grow, dR) * margin


def _apply_temporal_constraints(flame, prev_flame, flame_region, flow=None, gap=0, max_gap=3, max_grow=None):
    # 有证据的时序并集：前帧火焰落在「当前帧证据(外扩)」内的部分补回来，
    # 稳定火焰尾端和尾部宽度。当前帧完全无证据时，在允许的连续断帧数内前向继承前帧火焰，
    # 使相邻帧（如前帧有火、后帧漏检）保持相似的火焰分割结果。
    if prev_flame is None or not prev_flame.any():
        return flame
    propagated = _warp_mask_with_flow(prev_flame, flow)
    if not propagated.any():
        return flame
    # 限幅：前帧火焰经光流传播后的漂移/扩张不得超过历史扩张速度给出的上限，
    # 避免单帧被光流噪声拉出很远(如帧41右下角错误囊括)。
    if max_grow is not None:
        lim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(max_grow) + 1, 2 * int(max_grow) + 1))
        limit_region = cv2.dilate(prev_flame, lim_kernel)
        propagated = ((propagated > 0) & (limit_region > 0)).astype(np.uint8)
        if not propagated.any():
            return flame
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
    if flame.any():
        # 当前检测只抓到上一帧火焰的一小片(候选只覆盖一角)时，判定为检测失败：
        # 整体继承上一帧火焰，避免主火焰因检测收缩而被丢弃(如帧38)。
        if float(flame.sum()) < 0.2 * float(propagated.sum()):
            return np.maximum(flame, propagated)
        # 当前帧有 SAM 火焰：在「当前火焰外扩」内补回前帧火焰，稳定尾端/尾部宽度
        evidence = cv2.dilate(flame, kernel)
        persist = ((propagated > 0) & (evidence > 0)).astype(np.uint8)
        merged = np.maximum(flame, persist)
        # SAM 有时把本该连成一团的火焰切碎成多块(相邻帧本是一团却裂成两块)。
        # 此时前帧火焰经光流传播仍是连通的整体，用它把碎片桥接起来：
        # 并入与当前火焰重叠的前帧火焰整块，再做一次闭运算把裂缝连上。
        n_comp = cv2.connectedComponentsWithStats((flame > 0).astype(np.uint8), 8)[0]
        if n_comp - 1 > 1:
            pn, plabels, _, _ = cv2.connectedComponentsWithStats((propagated > 0).astype(np.uint8), 8)
            bridge = np.zeros_like(flame, dtype=np.uint8)
            for c in range(1, pn):
                pcomp = (plabels == c).astype(np.uint8)
                if int((pcomp & merged).sum()) > 0:
                    bridge = np.maximum(bridge, pcomp)
            merged = np.maximum(merged, bridge)
            merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, kernel)
        return merged
    if flame_region is not None and flame_region.any():
        # 候选只覆盖上一帧火焰的一小片(检测失败/光流验证未通过)时，整体继承上一帧火焰
        if float((flame_region > 0).sum()) < 0.2 * float(propagated.sum()):
            return propagated
        # 当前帧无 SAM 火焰但有候选区域（SAM 抖动/失败）：在「候选外扩」内补回前帧火焰
        evidence = cv2.dilate(flame_region, kernel)
        return ((propagated > 0) & (evidence > 0)).astype(np.uint8)
    # 当前帧既无候选也无火焰：连续断帧数未超限时，直接前向继承前帧火焰
    if gap < max_gap:
        return propagated
    return flame


def _assign_flames(flame, splash_masks, splash_ids, solid_dist, flame_regions, seg_cfg, flame_cfg, prev_flame_by_pid=None, flow=None):
    # 前向传播上一帧每颗颗粒的火焰 mask，作为本帧「火焰 ID 延续」的时序先验。
    # 与 _apply_temporal_constraints 用同一个 flow（前帧 -> 本帧），方向一致。
    warped = {}
    if prev_flame_by_pid:
        for pid, m in prev_flame_by_pid.items():
            wm = _warp_mask_with_flow(m, flow)
            if wm is not None and wm.any():
                warped[pid] = wm

    # 本帧在场的颗粒(排除贴主体液滴的)，记录其稳定 pid 与到颗粒 mask 的最近距离图。
    present = {}   # pid -> 到颗粒 mask 的最近距离图
    for i, particle_mask in enumerate(splash_masks):
        if solid_dist is not None and particle_mask.any() and solid_dist[particle_mask == 1].min() < flame_cfg.detach_dist:
            continue
        pid = splash_ids[i] if i < len(splash_ids) else -1
        present[pid] = cv2.distanceTransform((particle_mask == 0).astype(np.uint8), cv2.DIST_L2, 5)

    # 每个火焰连通域做「唯一归属」，火焰 ID 跨帧延续：
    # 优先沿用上一帧拥有该火焰的颗粒(即使本帧已飞出视野也保留其原 ID)，其次才按最近颗粒分配，
    # 避免同一团火因 SAM 抖动被切给多颗颗粒、造成有火颗粒数逐帧跳变。
    owner = np.full(flame.shape, -1, dtype=np.int32)
    for region_mask, _ in flame_regions:
        # 1) 时序延续优先：上一帧拥有该火焰的颗粒，其传播后的火焰 mask 与本连通域重叠
        #    (前后火焰相差不大) → 整团保留同一 ID；颗粒飞出后火焰仍沿用其原 ID。
        best_pid, best_ov = None, 0
        for pid, wm in warped.items():
            ov = int((wm & region_mask).sum())
            if ov > best_ov:
                best_pid, best_ov = pid, ov
        if best_pid is not None:
            owner[region_mask > 0] = best_pid
            continue
        # 2) 新火焰(无延续)：按「火焰根部」归给最近在场颗粒——核心锚点(≤assign_dist)触及本连通域，
        #    取到颗粒最近距离最小的那颗，整团唯一归属。
        touched = [pid for pid, pd in present.items() if int((region_mask & (pd <= flame_cfg.assign_dist)).sum()) > 0]
        if not touched:
            continue
        best_pid = min(touched, key=lambda pid: float(present[pid][region_mask > 0].min()))
        owner[region_mask > 0] = best_pid

    # 每个 pid(在场或已飞出)生成掩码并并集
    flame_by_pid = {}
    assigned = np.zeros_like(flame, dtype=np.uint8)
    for pid in np.unique(owner[owner >= 0]):
        pmask = (owner == pid).astype(np.uint8)
        pmask = remove_small_regions(pmask, seg_cfg.min_area)
        if pmask.sum() == 0:
            continue
        flame_by_pid[int(pid)] = pmask
        assigned = np.maximum(assigned, pmask)

    return flame_by_pid, assigned


def _mask_bgr(mask):
    return cv2.cvtColor((mask.astype(np.uint8) * 255), cv2.COLOR_GRAY2BGR)


def _label_panel(panel, title):
    out = panel.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 230), 24), (0, 0, 0), -1)
    cv2.putText(out, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _make_diagnostic(image_bgr, gray, labels, particle_union, flame_candidate, flame_raw, valid_flame, vis, flame_cfg):
    levels = (labels * (255 // max(1, flame_cfg.n_gray_levels - 1))).astype(np.uint8)
    panels = [
        _label_panel(image_bgr, "01 original"),
        _label_panel(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), "02 gray"),
        _label_panel(cv2.applyColorMap(levels, cv2.COLORMAP_VIRIDIS), "03 gray levels"),
        _label_panel(_mask_bgr(particle_union), "04 particle mask"),
        _label_panel(_mask_bgr(flame_candidate), "05 flame candidate"),
        _label_panel(_mask_bgr(flame_raw), "06 raw flame"),
        _label_panel(_mask_bgr(valid_flame), "07 final flame"),
        _label_panel(vis, "08 combined"),
    ]
    return np.hstack(panels)


def _fill_sandwiched_empty(run_dir, project, seg_cfg, window=3):
    flames_dir = os.path.join(run_dir, "flames")
    files = sorted(f for f in os.listdir(flames_dir) if f.lower().endswith(".png"))
    if not files:
        return

    masks = []
    for f in files:
        m = imread_unicode(os.path.join(flames_dir, f), cv2.IMREAD_GRAYSCALE)
        masks.append((m > 0).astype(np.uint8) if m is not None else np.zeros((512, 384), dtype=np.uint8))

    for i in range(len(masks)):
        if masks[i].any():
            continue
        left = any(masks[j].any() for j in range(max(0, i - window), i))
        right = any(masks[j].any() for j in range(i + 1, min(len(masks), i + 1 + window)))
        if left and right:
            for j in range(i - 1, -1, -1):
                if masks[j].any():
                    masks[i] = masks[j].copy()
                    break

    for f, m in zip(files, masks):
        imwrite_unicode(os.path.join(flames_dir, f), (m * 255).astype(np.uint8))

        stem = os.path.splitext(f)[0]
        image_bgr = imread_unicode(os.path.join(project.image_dir, stem + ".bmp"))
        if image_bgr is None:
            continue
        vis = image_bgr.copy()
        overlay = vis.copy()
        overlay[m == 1] = FLAME_COLOR
        vis = cv2.addWeighted(overlay, seg_cfg.alpha, vis, 1 - seg_cfg.alpha, 0)
        particle = imread_unicode(os.path.join(run_dir, "particles", f), cv2.IMREAD_GRAYSCALE)
        if particle is not None and particle.any():
            overlay = vis.copy()
            overlay[particle > 0] = PARTICLE_COLOR
            vis = cv2.addWeighted(overlay, seg_cfg.alpha, vis, 1 - seg_cfg.alpha, 0)
        imwrite_unicode(os.path.join(run_dir, "combined", f), vis)


def _save_debug(run_dir, stem, gray_raw, particle_union, debug_info, flame, valid_flame):
    if debug_info is None:
        return
    debug_dir = os.path.join(run_dir, "debug")
    os.makedirs(debug_dir, exist_ok=True)

    rim = debug_info["rim"]
    rim_bin = debug_info["rim_bin"]
    rim_closed = debug_info["rim_closed"]
    components = debug_info["components"]
    candidate = debug_info["candidate"]

    imwrite_unicode(os.path.join(debug_dir, f"{stem}_gray.png"), cv2.cvtColor(gray_raw, cv2.COLOR_GRAY2BGR))
    imwrite_unicode(os.path.join(debug_dir, f"{stem}_rim.png"), cv2.applyColorMap(rim.astype(np.uint8), cv2.COLORMAP_VIRIDIS))
    imwrite_unicode(os.path.join(debug_dir, f"{stem}_rim_bin.png"), cv2.cvtColor((rim_bin > 0).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))
    imwrite_unicode(os.path.join(debug_dir, f"{stem}_rim_closed.png"), cv2.cvtColor((rim_closed > 0).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))
    imwrite_unicode(os.path.join(debug_dir, f"{stem}_particle_union.png"), cv2.cvtColor((particle_union > 0).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))
    imwrite_unicode(os.path.join(debug_dir, f"{stem}_candidate.png"), cv2.cvtColor((candidate > 0).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))
    imwrite_unicode(os.path.join(debug_dir, f"{stem}_sam.png"), cv2.cvtColor((flame > 0).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))
    imwrite_unicode(os.path.join(debug_dir, f"{stem}_final.png"), cv2.cvtColor((valid_flame > 0).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))

    vis = cv2.cvtColor(gray_raw, cv2.COLOR_GRAY2BGR)
    for idx, (contour, area, dist, cs) in enumerate(components):
        cv2.drawContours(vis, [contour], -1, (0, 255, 0), 2)
        M = cv2.moments(contour)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            label = f"{idx}:A{int(area)} D{dist:.0f} C{cs:.2f}"
            cv2.putText(vis, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    imwrite_unicode(os.path.join(debug_dir, f"{stem}_contours.png"), vis)


def run_flame_pipeline(
    dataset=None,
    limit=None,
    min_area=None,
    gray_min=None,
    rim_kernel=None,
    rim_thresh=None,
    flow_mag_thresh=None,
    detach_dist=None,
    solid_dist=None,
    assign_dist=None,
    flow_scale=None,
    save_diag=True,
    flame_image_dir=None,
    particle_masks_json=None,
    use_flame_sam=True,
    use_temporal_constraint=True,
    output_dir=None,
    use_gt_as_input=False,
):
    image_dir = resolve_image_dir(PROJECT.image_dir, dataset)
    label = dataset_label(image_dir, PROJECT.image_dir)
    output_base = os.path.join(PROJECT.output_dir, label) if label else PROJECT.output_dir
    project = replace(PROJECT, image_dir=image_dir, output_dir=output_base)
    seg_cfg = replace(
        SEGMENTATION,
        min_area=SEGMENTATION.min_area if min_area is None else min_area,
    )
    flame_cfg = replace(
        FLAME,
        gray_min=FLAME.gray_min if gray_min is None else gray_min,
        rim_kernel=FLAME.rim_kernel if rim_kernel is None else rim_kernel,
        rim_thresh=FLAME.rim_thresh if rim_thresh is None else rim_thresh,
        flow_mag_thresh=FLAME.flow_mag_thresh if flow_mag_thresh is None else flow_mag_thresh,
        detach_dist=FLAME.detach_dist if detach_dist is None else detach_dist,
        solid_dist=FLAME.solid_dist if solid_dist is None else solid_dist,
        assign_dist=FLAME.assign_dist if assign_dist is None else assign_dist,
        flow_scale=FLAME.flow_scale if flow_scale is None else flow_scale,
    )
    run_dir = output_dir or next_run_dir(project.output_dir)
    for subdir in ("combined", "particles", "flames", "diagnostics"):
        os.makedirs(os.path.join(run_dir, subdir), exist_ok=True)
    print(f"Output directory: {run_dir}\n")

    print("Input directory:", project.image_dir)
    particle_masks_json = particle_masks_json or project.upstream_masks_json
    print("[1/3] Loading upstream particle masks:", particle_masks_json)
    upstream = _load_upstream_masks(particle_masks_json)

    print("[2/3] Loading SAM:", project.sam_checkpoint)
    predictor = load_sam_predictor(project.sam_checkpoint, project.sam_model_type, project.device)

    images = list_images(project.image_dir, limit)
    do_flatten = (label in project.flatten_datasets) if label else False
    bg = None
    if do_flatten:
        full_images = list_images(project.image_dir, None)
        step = max(1, len(full_images) // 60)
        print(f"    Flat-field correction enabled for '{label}' (percentile={flame_cfg.bg_percentile}, step={step}) ...")
        bg = estimate_background(full_images, project.image_dir, step=step, percentile=flame_cfg.bg_percentile)
    print(f"[3/3] Images to process: {len(images)}\n")
    save_run_metadata(
        run_dir,
        project,
        seg_cfg,
        flame_cfg,
        cli_args={
            "dataset": dataset,
            "limit": limit,
            "min_area": min_area,
            "gray_min": gray_min,
            "rim_kernel": rim_kernel,
            "rim_thresh": rim_thresh,
            "flow_mag_thresh": flow_mag_thresh,
            "detach_dist": detach_dist,
            "solid_dist": solid_dist,
            "assign_dist": assign_dist,
            "flow_scale": flow_scale,
            "save_diag": save_diag,
            "particle_masks_json": particle_masks_json,
            "use_flame_sam": use_flame_sam,
            "use_temporal_constraint": use_temporal_constraint,
            "use_gt_as_input": use_gt_as_input,
        },
        image_count=len(images),
    )

    csv_rows = []
    gt_masks = None
    prev_gray = None
    prev_flame = None
    prev_flame_gap = 0
    prev_flame_by_pid = {}
    flame_radii = []   # 各帧火焰等效半径 sqrt(area/pi) 历史，用于估算扩张速度

    for idx, filename in enumerate(images, 1):
        stem = os.path.splitext(filename)[0]
        image_bgr = imread_unicode(os.path.join(project.image_dir, filename))
        if image_bgr is None:
            print(f"  [{idx}/{len(images)}] {filename}: read failed")
            continue
        h, w = image_bgr.shape[:2]
        if use_gt_as_input and gt_masks is None:
            gt_masks = load_gt_masks(os.path.join(project.image_dir, "gt"), h, w)
        if gt_masks is None:
            gt_masks = {}

        # 火焰检测用的图（可选，默认同原始图）；颗粒检测始终用原始图
        flame_bgr = image_bgr
        if flame_image_dir is not None:
            fb = imread_unicode(os.path.join(flame_image_dir, filename))
            if fb is not None:
                flame_bgr = fb

        # 颗粒检测框来自上一个项目，mask 在这里用 SAM 精修（原始图），与原管线一致
        predictor.set_image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        splash_masks, splash_ids, splash_centroids, solid_union, particle_union = _load_particles_upstream(
            upstream, filename, predictor, h, w, seg_cfg
        )
        n_splash = len(splash_masks)

        # 火焰检测灰度用 flame_bgr；flame_image_dir 指定时不重复内部平场
        gray_raw = cv2.cvtColor(flame_bgr, cv2.COLOR_BGR2GRAY)
        if flame_image_dir is None:
            gray = gray_raw.astype(np.float32)
            if bg is not None:
                gray = np.clip(gray - bg, 0, 255)
                if flame_cfg.flatten_gain != 1.0:
                    gray = np.clip(gray * flame_cfg.flatten_gain, 0, 255)
            gray = gray.astype(np.uint8)
        else:
            gray = gray_raw

        rim = segment_flame_rim(gray_raw, flame_cfg.rim_kernel, flame_cfg.rim_thresh)
        flame_candidate = (rim & (particle_union == 0)).astype(np.uint8)
        labels, centers = segment_gray_kmeans(gray, flame_cfg.n_gray_levels)

        flow = None
        mag = None
        if prev_gray is not None:
            flow = compute_flow(prev_gray, gray, flame_cfg.flow_scale)
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)

        # 火焰 SAM 精修用 flame_bgr（增强图或原始图）
        predictor.set_image(cv2.cvtColor(flame_bgr, cv2.COLOR_BGR2RGB))

        debug_info = None
        flame_region = None
        if stem in gt_masks:
            flame = _segment_flame_with_gt(gt_masks[stem], predictor, w, h, seg_cfg)
        else:
            flame, debug_info = _segment_flame_near_particles(
                gray, splash_masks, particle_union, mag, predictor, seg_cfg, flame_cfg, use_sam=use_flame_sam
            )
            flame_region = debug_info["candidate"] if debug_info is not None else None

            # 估算历史扩张速度，用于限幅孤儿探测与时序继承的单帧漂移/扩张。
            max_grow = _expansion_grow(flame_radii) if use_temporal_constraint else None

            # 孤儿火焰探测：颗粒飞出视野后，其火焰若仍在原地(位置基本不变)，不应只靠前向继承。
            # 对「上一帧有火、本帧已不在场」的颗粒，用其上一帧火焰(光流传播)的位置做锚点，
            # 再走一遍亮边→闭合→SAM 分割，有结果就并入当前火焰，沿用其原 ID。
            # 只对「已飞出颗粒」补探测，避免对在场颗粒的火焰重复分割、把远处固定亮区误当火焰。
            if prev_flame_by_pid:
                present_ids = set(splash_ids)
                orphan_anchors = []
                for pid, m in prev_flame_by_pid.items():
                    if pid not in present_ids:
                        wm = _warp_mask_with_flow(m, flow)
                        if wm is not None and wm.any():
                            orphan_anchors.append(wm)
                if orphan_anchors:
                    # 补探测按「上一帧火焰位置基本不变」搜，半径不该随火焰面积放大：
                    # 把 particle_search_k 归零，使搜索半径固定回 assign_dist*0.5。
                    probe_cfg = replace(flame_cfg, particle_search_k=0.0)
                    # cover_anchors=False：孤儿探测的锚点是上一帧火焰，不应被「覆盖颗粒」步骤整块加回火焰
                    orphan_flame, _ = _segment_flame_near_particles(
                        gray, orphan_anchors, particle_union, mag, predictor, seg_cfg, probe_cfg, use_sam=use_flame_sam, cover_anchors=False
                    )
                    if orphan_flame is not None and orphan_flame.any():
                        # 只保留「确实贴近上一帧火焰位置」的结果，避免把远处固定亮区误当火焰。
                        anchor_union = np.zeros_like(orphan_flame, dtype=np.uint8)
                        for a in orphan_anchors:
                            anchor_union = np.maximum(anchor_union, a)
                        anchor_dist = cv2.distanceTransform((anchor_union == 0).astype(np.uint8), cv2.DIST_L2, 5)
                        clip_dist = max_grow if max_grow is not None else flame_cfg.assign_dist
                        orphan_flame = ((orphan_flame > 0) & (anchor_dist <= clip_dist)).astype(np.uint8)
                        if orphan_flame.any():
                            flame = np.maximum(flame, orphan_flame)

            if use_temporal_constraint:
                flame = _apply_temporal_constraints(
                    flame,
                    prev_flame,
                    flame_region,
                    flow,
                    prev_flame_gap,
                    flame_cfg.temporal_max_gap,
                    max_grow=max_grow,
                )

        # 更新连续断帧计数：GT 帧或当前帧有候选证据时清零，否则累加。
        # 用于限制时序前向继承的连续帧数，避免火焰被无限拖长。
        if stem in gt_masks or (flame_region is not None and flame_region.any()):
            prev_flame_gap = 0
        else:
            prev_flame_gap += 1

        solid_dist = None
        if solid_union.any():
            solid_dist = cv2.distanceTransform((solid_union == 0).astype(np.uint8), cv2.DIST_L2, 5)
            if stem not in gt_masks:
                flame = (flame & (solid_dist >= flame_cfg.solid_dist)).astype(np.uint8)

        if stem not in gt_masks and solid_dist is not None:
            for particle_mask in splash_masks:
                if particle_mask.any() and solid_dist[particle_mask == 1].min() < flame_cfg.detach_dist:
                    particle_dist = cv2.distanceTransform((particle_mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
                    flame = (flame & (particle_dist >= flame_cfg.assign_dist)).astype(np.uint8)

        flame_regions = connected_regions(flame, seg_cfg.min_area)
        flame_by_pid, valid_flame = _assign_flames(
            flame, splash_masks, splash_ids, solid_dist, flame_regions, seg_cfg, flame_cfg,
            prev_flame_by_pid=prev_flame_by_pid, flow=flow,
        )

        _save_debug(run_dir, stem, gray_raw, particle_union, debug_info, flame, valid_flame)

        vis = image_bgr.copy()
        overlay = vis.copy()
        overlay[valid_flame == 1] = FLAME_COLOR
        vis = cv2.addWeighted(overlay, seg_cfg.alpha, vis, 1 - seg_cfg.alpha, 0)
        for i, particle_mask in enumerate(splash_masks):
            overlay = vis.copy()
            overlay[particle_mask == 1] = PARTICLE_COLOR
            vis = cv2.addWeighted(overlay, seg_cfg.alpha, vis, 1 - seg_cfg.alpha, 0)
            cx, cy = int(splash_centroids[i][0]), int(splash_centroids[i][1])
            pid = splash_ids[i] if i < len(splash_ids) else i
            cv2.putText(vis, f"ID{pid}", (cx + 6, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, PARTICLE_COLOR, 2, cv2.LINE_AA)

        imwrite_unicode(os.path.join(run_dir, "combined", f"{stem}.png"), vis)
        imwrite_unicode(os.path.join(run_dir, "particles", f"{stem}.png"), particle_union * 255)
        imwrite_unicode(os.path.join(run_dir, "flames", f"{stem}.png"), valid_flame * 255)

        if save_diag:
            diag = _make_diagnostic(image_bgr, gray, labels, particle_union, flame_candidate, flame, valid_flame, vis, flame_cfg)
            imwrite_unicode(os.path.join(run_dir, "diagnostics", f"{stem}.png"), diag)

        present_pids = set(splash_ids)
        for i in range(n_splash):
            pid = splash_ids[i] if i < len(splash_ids) else i
            pm = flame_by_pid.get(pid)
            flame_area = int(pm.sum()) if pm is not None else 0
            csv_rows.append({
                "filename": filename,
                "particle_id": pid,
                "flame_id": pid if flame_area > 0 else -1,
                "has_flame": 1 if flame_area > 0 else 0,
                "flame_area": flame_area,
            })
        # 孤儿火焰：颗粒已飞出视野，火焰仍保留其原颗粒 ID
        for pid, pm in flame_by_pid.items():
            if pid not in present_pids:
                csv_rows.append({
                    "filename": filename,
                    "particle_id": pid,
                    "flame_id": pid,
                    "has_flame": 1,
                    "flame_area": int(pm.sum()),
                })

        prev_gray = gray.copy()
        prev_flame = flame.copy()
        # 记录本帧火焰等效半径，供下一帧估算扩张速度(限幅前向继承的漂移)。
        if flame.any():
            flame_radii.append(float(np.sqrt(float(flame.sum()) / np.pi)))
            flame_radii = flame_radii[-6:]
        # 重建下一帧的时序先验：本帧每团火焰(含飞出颗粒的孤儿火焰)按原颗粒 pid 索引。
        prev_flame_by_pid = flame_by_pid
        burning_count = len(flame_by_pid)
        print(f"  [{idx}/{len(images)}] {filename}: splash={n_splash}, flames={burning_count}, gray_centers={[round(c) for c in centers]}")

    csv_path = os.path.join(run_dir, "correspondence.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "particle_id", "flame_id", "has_flame", "flame_area"])
        writer.writeheader()
        writer.writerows(csv_rows)

    # 调试阶段暂关闭补帧：先看真实算法输出
    # _fill_sandwiched_empty(run_dir, project, seg_cfg)

    print(f"\n[3/3] Done. Images: {len(images)}")
    print(f"  Combined:       {os.path.join(run_dir, 'combined')}")
    print(f"  Particle masks: {os.path.join(run_dir, 'particles')}")
    print(f"  Flame masks:    {os.path.join(run_dir, 'flames')}")
    print(f"  Diagnostics:    {os.path.join(run_dir, 'diagnostics')}")
    print(f"  CSV:            {csv_path}")
    return run_dir
