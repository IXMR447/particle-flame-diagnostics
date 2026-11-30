# -*- coding: utf-8 -*-
"""
逐帧特征提取 + 颗粒跨帧追踪 + 火焰↔颗粒统一 ID。

形态特征(面积/质心/尖端/长宽/长宽比/方向)与原始 analyze_flame.py 的循环体
一一对应, 逻辑、阈值、数值运算完全相同。

ID 语义(与上游 correspondence.csv 一致):
    particle_id 与 flame_id 是统一且跨帧稳定的 ID——火焰沿用其所属颗粒的
    稳定 particle_id(即 flame_id == particle_id)。「所属颗粒」按火焰根部
    (离火焰像素最近的颗粒)判定, 而非火焰质心, 以免尾焰过长时误配到穿过的
    飞溅液滴。原有的 nearest_particle(帧内索引)与 nearest_dist 保持不变。
"""

import os

import numpy as np
import cv2

from . import config
from . import correspondence
from .io_utils import imread_gray_unicode


def _match_particles(centroids, particle_tracks):
    """把当前帧颗粒质心匹配到已有轨迹, 返回每个质心的稳定 particle_id。

    贪心最近邻: 距离 <= config.PARTICLE_TRACK_DIST 的候选对按距离升序匹配,
    已匹配的质心/轨迹不再参与; 未匹配的质心开新 ID。同步更新各轨迹最新质心。
    """
    pairs = []
    for ci, (cx, cy) in enumerate(centroids):
        for ti, t in enumerate(particle_tracks):
            d = np.hypot(cx - t["centroid"][0], cy - t["centroid"][1])
            if d <= config.PARTICLE_TRACK_DIST:
                pairs.append((d, ci, ti))
    pairs.sort(key=lambda p: p[0])

    used_c, used_t = set(), set()
    ids = [None] * len(centroids)
    for _, ci, ti in pairs:
        if ci in used_c or ti in used_t:
            continue
        ids[ci] = particle_tracks[ti]["id"]
        used_c.add(ci)
        used_t.add(ti)

    for ci in range(len(centroids)):
        if ids[ci] is None:
            new_id = len(particle_tracks)
            particle_tracks.append({"id": new_id, "centroid": centroids[ci]})
            ids[ci] = new_id
        else:
            for t in particle_tracks:
                if t["id"] == ids[ci]:
                    t["centroid"] = centroids[ci]
                    break
    return ids


def _extract_one(fname, particle_tracks, rows, particle_dets, corr):
    stem = os.path.splitext(fname)[0]
    frame = int(stem)
    flame = imread_gray_unicode(os.path.join(config.FLAME_DIR, fname))
    particle = imread_gray_unicode(os.path.join(config.PARTICLE_DIR, fname))
    h, w = flame.shape

    # 到最近颗粒的距离图(用于尖端检测)
    if particle.any():
        pdist = cv2.distanceTransform((particle == 0).astype(np.uint8),
                                      cv2.DIST_L2, 5)
    else:
        pdist = np.full((h, w), np.inf, dtype=np.float32)

    # 到最近火焰像素的距离图(用于确定火焰根部所属颗粒)
    if flame.any():
        fdist = cv2.distanceTransform((flame == 0).astype(np.uint8),
                                      cv2.DIST_L2, 5)
    else:
        fdist = np.full((h, w), np.inf, dtype=np.float32)

    # 颗粒连通域: 质心 + 面积(与原始脚本一致, 不过滤)
    pnum, _, pstats, pcents = cv2.connectedComponentsWithStats(particle, 8)
    particle_centroids = [(float(pcents[j][0]), float(pcents[j][1]))
                          for j in range(1, pnum)]
    particle_areas = [int(pstats[j, cv2.CC_STAT_AREA]) for j in range(1, pnum)]

    # ---- 颗粒跨帧追踪(稳定 particle_id) ----
    particle_ids = _match_particles(particle_centroids, particle_tracks)
    for (cx, cy), pid, area in zip(particle_centroids, particle_ids, particle_areas):
        particle_dets.append({"frame": frame, "particle_id": int(pid),
                              "x": cx, "y": cy, "area": area})

    # 火焰连通域
    fnum, flabels, fstats, fcents = cv2.connectedComponentsWithStats(flame, 8)
    n_flames = 0
    for j in range(1, fnum):
        area = int(fstats[j, cv2.CC_STAT_AREA])
        if area < config.MIN_AREA:
            continue
        n_flames += 1
        fm = (flabels == j)
        ys, xs = np.where(fm)
        centroid = (float(xs.mean()), float(ys.mean()))

        # ---- 形态特征(最小外接矩形) ----
        pts = np.column_stack([xs, ys]).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        (_, _), (rw, rh), angle = rect
        length = max(rw, rh)
        width = min(rw, rh)
        aspect = length / width if width > 0 else 0.0

        # ---- 尖端 = 火焰内离最近颗粒最远的像素 ----
        d_inside = pdist[fm]
        tip_i = int(np.argmax(d_inside))
        tip = (float(xs[tip_i]), float(ys[tip_i]))

        # ---- 颗粒关联: 所属颗粒 = 火焰根部(离火焰像素最近的颗粒) ----
        # 尾焰的颗粒位于火焰根部而非质心处, 故用「颗粒质心到火焰的最小距离」
        # 而非「到火焰质心的距离」判定归属, 避免尾焰过长时误配到飞溅液滴。
        nearest_pid, nearest_pd = -1, float("inf")
        for pi, (cx, cy) in enumerate(particle_centroids):
            pd = float(fdist[int(cy), int(cx)])
            if pd < nearest_pd:
                nearest_pd, nearest_pid = pd, pi
        nearest_particle_id = particle_ids[nearest_pid] if nearest_pid >= 0 else -1

        # ---- 统一 ID: 火焰沿用其所属颗粒的稳定 particle_id ----
        flame_id = nearest_particle_id

        row = {
            "frame": frame, "flame_id": flame_id,
            "area": area,
            "centroid_x": round(centroid[0], 1),
            "centroid_y": round(centroid[1], 1),
            "tip_x": round(tip[0], 1),
            "tip_y": round(tip[1], 1),
            "length": round(length, 1),
            "width": round(width, 1),
            "aspect_ratio": round(aspect, 3),
            "angle": round(angle, 1),
            "nearest_particle": nearest_pid,
            "nearest_particle_id": nearest_particle_id,
            "nearest_dist": round(nearest_pd, 1),
        }
        # ---- 物理单位(标定后自动追加) ----
        if config.is_calibrated():
            k = config.MM_PER_PX
            row["area_mm2"] = round(area * k * k, 2)
            row["length_mm"] = round(length * k, 3)
            row["width_mm"] = round(width * k, 3)
            row["nearest_dist_mm"] = round(nearest_pd * k, 3)
        rows.append(row)

    # ---- 与 correspondence.csv 交叉校验本帧拥有火焰的颗粒数 ----
    frame_corr = corr.get(frame)
    if frame_corr is not None:
        n_burn = sum(1 for h in frame_corr.values() if h == 1)
        if n_burn != n_flames:
            print(f"[correspondence] 帧 {frame}: 掩码检测到 {n_flames} 个火焰, "
                  f"对应表标记 {n_burn} 个颗粒有火焰(可能为包络火焰或数据不一致)")


def extract_all(flame_files):
    """逐帧提取特征 + 颗粒跨帧追踪, 返回 (特征行列表, 颗粒检测列表)。

    读取上游 correspondence.csv(颗粒↔火焰权威对应表), 用于交叉校验每帧
    拥有火焰的颗粒数; 火焰 ID 统一沿用所属颗粒的 particle_id。
    """
    corr = correspondence.read_correspondence(config.CORRESPONDENCE_CSV)
    if corr:
        print(f"已读取 correspondence.csv: {len(corr)} 帧颗粒-火焰对应关系")
    particle_tracks = []
    rows = []
    particle_dets = []
    for fname in flame_files:
        _extract_one(fname, particle_tracks, rows, particle_dets, corr)
    return rows, particle_dets
