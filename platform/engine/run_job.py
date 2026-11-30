# -*- coding: utf-8 -*-
"""任务执行器：在「算法解释器」里运行，被 server.py 以子进程方式拉起。

它不修改原始项目任何文件，只做三件事：
  1. 把平台表单的参数注入原始模块（01 直接调用函数，02 用 dataclasses.replace
     替换模块级冻结配置，03 用运行期赋值替换全局变量）；
  2. 把三个模块串进同一个 job 目录，解决原来三套输出命名不一致的问题；
  3. 输出结构化标记（@@STAGE / @@PROGRESS / @@SUMMARY），供前端画进度。
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path


def say(message):
    print(message, flush=True)


def stage_marker(stage):
    print(f"@@STAGE {stage}", flush=True)


def summary_marker(stage, payload):
    print(f"@@SUMMARY {stage} " + json.dumps(payload, ensure_ascii=False), flush=True)


def load_cfg(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _px_size_mm(params):
    um = float(params.get("pixel_size_um") or 0)
    return um / 1000.0 if um > 0 else None


# --------------------------------------------------------------------------- 阶段一


def stage1(cfg, job_dir):
    code_root = Path(cfg["code_root"])
    sys.path.insert(0, str(code_root / "01_颗粒检测与追踪" / "src"))
    import run_pipeline as rp  # noqa: E402
    import export_masks as em  # noqa: E402

    p = cfg["params"]
    images_dir = Path(cfg["dataset_dir"])
    out_dir = job_dir / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = rp.list_images(images_dir)
    limit = int(p.get("limit") or 0)
    if limit > 0:
        image_paths = image_paths[:limit]
    if not image_paths:
        raise RuntimeError(f"目录中没有图像：{images_dir}")

    say(f"图像序列：{images_dir}（{len(image_paths)} 帧）")
    say(f"YOLO 权重：{cfg['weights_yolo']}")

    model = rp.YOLO(str(cfg["weights_yolo"]))
    say(f"模型任务：{model.task}")
    say(f"模型类别：{rp.normalize_names(model.names)}")

    target_ids = rp.parse_target_classes(p.get("target_class") or None, model.names)
    device = None if p.get("device") == "auto" else p.get("device")

    say(f"开始推理：conf={p['conf']} imgsz={p['imgsz']} device={device or 'auto'}")
    t0 = time.time()
    detections = rp.run_inference(
        model=model,
        image_paths=image_paths,
        target_class_ids=None,          # 先取全部类别：下游火焰需要「主体液滴」
        conf=float(p["conf"]),
        imgsz=int(p["imgsz"]),
        device=device,
    )
    say(f"推理完成：{len(detections)} 个实例，用时 {time.time() - t0:.1f}s")

    if p.get("suppress_overlap"):
        before = len(detections)
        detections = rp.suppress_overlapping_detections(
            detections, float(p["suppress_iou"]), float(p["suppress_center_ratio"])
        )
        say(f"同帧去重：{before} → {len(detections)}")

    from particle_sequence import segment_frames, assign_segment_tracks
    metadata_path = images_dir / "sequence_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    sparse = metadata.get("sequence_kind") == "annotated_sparse_subset"
    segments = segment_frames(image_paths, sparse)
    discontinuous = sparse or len(segments) > 1
    links_made = assign_segment_tracks(rp, detections, segments, p)
    if discontinuous:
        p = dict(p, micro_enabled=False)
        say(f"非连续输入：分为 {len(segments)} 段，缺帧处不关联；保留逐帧特征，停用微爆候选和时间速度推断")
    (out_dir / "sequence_summary.json").write_text(json.dumps({
        "sequence_contiguous": not discontinuous, "segments": segments,
        "micro_enabled": bool(p.get("micro_enabled", True)),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    masks_payload = em.build_masks_payload(detections)
    (out_dir / "masks.json").write_text(
        json.dumps(masks_payload, ensure_ascii=False), encoding="utf-8"
    )

    tracked = [d for d in detections if target_ids is None or int(d.class_id) in target_ids]
    df = rp.detections_to_dataframe(
        tracked,
        fps=float(p["fps"]),
        px_size_mm=_px_size_mm(p),
        interpolate_missing=bool(p["interpolate_missing"]),
        fit_tracks=bool(p["fit_tracks"]),
        track_fit_degree=int(p["track_fit_degree"]),
        use_fitted_for_speed=bool(p["use_fitted_for_speed"]),
    )
    if discontinuous:
        for column in df.columns:
            if "speed" in column or column.endswith("_s") or column in ("vx_px_s", "vy_px_s"):
                df[column] = float("nan")
    df = rp.add_track_quality_columns(df, min_real_points=int(p["min_track_real_points"]))
    df.to_csv(out_dir / "result.csv", index=False, encoding="utf-8-sig")
    df.to_excel(out_dir / "result.xlsx", index=False)
    from microexplosion import detect_candidates
    first_image = rp.read_image(image_paths[0])
    micro_events = detect_candidates(df.to_dict("records"), p, len(image_paths),
                                    (first_image.shape[1], first_image.shape[0]) if first_image is not None else None)
    (out_dir / "microexplosion.json").write_text(
        json.dumps(micro_events, ensure_ascii=False, indent=2), encoding="utf-8")
    import pandas as pd
    pd.DataFrame([dict(parent_id=e["parent_id"], frame_index=e["frame_index"],
                       parent_frame=e["parent_frame"], child_ids=",".join(c["track_id"] for c in e["children"]),
                       child_count=e["child_count"], area_ratio=e["area_ratio"],
                       outward_count=e["outward_count"], status=e["status"]) for e in micro_events],
                 columns=["parent_id", "frame_index", "parent_frame", "child_ids", "child_count", "area_ratio", "outward_count", "status"]).to_csv(
                     out_dir / "microexplosion.csv", index=False, encoding="utf-8-sig")
    say(f"微爆候选：{len(micro_events)} 处（需人工核验，不等同于已确认微爆）")
    rp.build_track_summary(df).to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    say(f"result.csv：{len(df)} 行，{df['track_id'].nunique() if not df.empty else 0} 条轨迹")

    rp.draw_overlay(image_paths, detections, out_dir / "overlay")
    rp.draw_tracks(df, image_paths, out_dir / "tracks.png")

    if p.get("save_track_videos"):
        videos = rp.draw_track_videos(
            df, image_paths, out_dir / "tracks_videos", float(p["fps"]), float(p["video_slowdown"])
        )
        say(f"逐轨迹视频：{len(videos)} 段")
    if p.get("save_full_video"):
        from overview_video import build_overview
        build_overview(job_dir, cfg)

    summary_marker("1", {
        "frames": len(image_paths),
        "detections": len(detections),
        "tracks": int(df["track_id"].nunique()) if not df.empty else 0,
        "links": links_made,
        "microexplosion_candidates": len(micro_events),
    })


# --------------------------------------------------------------------------- 阶段二

FLAME_FIELDS = (
    "gray_min", "rim_kernel", "rim_thresh", "close_kernel", "close_iter",
    "min_region_area", "max_aspect", "min_circularity", "min_closure_score",
    "far_closure_penalty", "closure_n_angles", "particle_search_k", "assign_dist",
    "detach_dist", "solid_dist", "flame_dist_margin", "sam_refine_margin",
    "left_margin", "right_margin", "up_margin", "particle_present_dist",
    "flow_scale", "flow_mag_thresh", "flow_validate_thresh", "min_moving_ratio",
    "flow_boundary_thresh", "temporal_max_gap", "bg_percentile", "flatten_gain",
)


def stage2(cfg, job_dir):
    if not (Path(job_dir) / "stage1" / "result.csv").is_file():
        raise RuntimeError("请先完成颗粒追踪，再执行火焰分割")
    if cfg["params"].get("flame_backend", "yolo") == "yolo":
        from flame_yolo import run
        result = run(cfg, job_dir)
        summary_marker("2", result)
        if cfg["params"].get("save_full_video"):
            from overview_video import build_overview
            build_overview(job_dir, cfg)
        return
    code_root = Path(cfg["code_root"])
    sys.path.insert(0, str(code_root / "02_火焰分割与对应" / "src"))
    from dataclasses import replace

    from combustion_vision import flame_pipeline as fp
    from combustion_vision.config import FLAME, PROJECT, SEGMENTATION

    p = cfg["params"]
    masks_json = job_dir / "stage1" / "masks.json"
    if not masks_json.is_file():
        raise RuntimeError("找不到 stage1/masks.json，请先运行阶段 1")

    dataset_label = Path(cfg["dataset_dir"]).name
    device = "cuda" if p.get("sam_device") == "cuda" else "cpu"

    # 原始代码把 device / sam_checkpoint 写死在冻结配置里，这里在运行期替换。
    fp.PROJECT = replace(
        PROJECT,
        sam_checkpoint=str(cfg["weights_sam"]),
        sam_model_type=str(p["sam_model_type"]),
        device=device,
        flatten_datasets=(dataset_label,) if p.get("flat_field") else (),
        upstream_masks_json=str(masks_json),
    )
    fp.SEGMENTATION = replace(
        SEGMENTATION,
        min_area=int(p["sam_min_area"]),
        alpha=float(p["alpha"]),
    )
    fp.FLAME = replace(FLAME, **{key: p[key] for key in FLAME_FIELDS})

    say(f"SAM 权重：{cfg['weights_sam']}（{p['sam_model_type']}，{device}）")
    say(f"上游颗粒掩码：{masks_json}")
    say(f"平场校正：{'开' if p.get('flat_field') else '关'}；"
        f"火焰 SAM：{'开' if p.get('use_flame_sam') else '关'}；"
        f"时序约束：{'开' if p.get('use_temporal') else '关'}")

    run_dir = fp.run_flame_pipeline(
        dataset=cfg["dataset_dir"],
        limit=(int(p["limit"]) or None) if int(p.get("limit") or 0) > 0 else None,
        particle_masks_json=str(masks_json),
        output_dir=str(job_dir / "stage2"),
        use_flame_sam=bool(p.get("use_flame_sam")),
        use_temporal_constraint=bool(p.get("use_temporal")),
        save_diag=bool(p.get("save_diag")),
    )

    import csv
    csv_path = Path(run_dir) / "correspondence.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig"))) if csv_path.is_file() else []
    with_flame = [r for r in rows if r.get("has_flame") == "1"]
    max_area = max((int(float(r.get("flame_area") or 0)) for r in rows), default=0)
    say(f"对应表：{len(rows)} 行，有火 {len(with_flame)} 行，最大火焰面积 {max_area} px²")
    summary_marker("2", {
        "correspondence_rows": len(rows),
        "rows_with_flame": len(with_flame),
        "max_flame_area": max_area,
        "frames": len({r.get("filename") for r in rows}),
    })
    if p.get("save_full_video"):
        from overview_video import build_overview
        build_overview(job_dir, cfg)


# --------------------------------------------------------------------------- 阶段三


def stage3(cfg, job_dir):
    code_root = Path(cfg["code_root"])
    src = code_root / "03_耦合分析" / "src"
    sys.path.insert(0, str(src))

    from tailflame import config as tc

    p = cfg["params"]
    stage2_dir = job_dir / "stage2"
    if not (stage2_dir / "flames").is_dir():
        raise RuntimeError("找不到 stage2/flames，请先运行阶段 2")

    tc.GROUPS_DIR = str(job_dir)
    tc.OUTPUT_ROOT = str(job_dir / "stage3")
    tc.IMAGE_DIR = str(Path(cfg["dataset_dir"]))
    tc.TRACK_DIST = float(p["track_dist"])
    tc.MIN_AREA = int(p["coupling_min_area"])
    tc.PARTICLE_TRACK_DIST = float(p["particle_track_dist"])
    tc.FPS = float(p["video_fps"])

    fps = float(p.get("capture_fps") or 0) or float(p.get("fps") or 0)
    mm_per_px = float(p.get("mm_per_px") or 0) or _px_size_mm(p) or None
    tc.CAPTURE_FPS = fps if fps > 0 else None
    tc.MM_PER_PX = mm_per_px
    say(f"标定：帧率={tc.CAPTURE_FPS}，像素={tc.MM_PER_PX}，"
        f"物理单位={'启用' if tc.is_calibrated() else '未启用'}")

    from tailflame import analyze
    analyze.analyze_group("stage2")

    sys.path.insert(0, str(src / "coupling"))
    import analyze_coupling as ac
    ac.INPUT_DIR = job_dir / "stage3"
    ac.run_group("stage2")

    states = {}
    state_csv = job_dir / "stage3" / "stage2" / "coupling" / "state_summary.csv"
    if state_csv.is_file():
        import csv
        for row in csv.DictReader(state_csv.open(encoding="utf-8-sig")):
            key = row.get("state") or ""
            states[key] = states.get(key, 0) + 1
        say(f"燃烧状态分布：{states}")
    summary_marker("3", {"states": states})


STAGE_FUNCS = {"1": stage1, "2": stage2, "3": stage3}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--stages", default="1,2,3")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    job_dir = Path(args.job)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]

    for stage in stages:
        if stage not in STAGE_FUNCS:
            say(f"未知阶段：{stage}")
            return 2
        stage_marker(stage)
        target_name = {"1": "stage1", "2": "stage2", "3": "stage3"}[stage]
        (job_dir / target_name).mkdir(parents=True, exist_ok=True)
        try:
            STAGE_FUNCS[stage](cfg, job_dir)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            say(f"阶段 {stage} 失败")
            return 1
    say("全部阶段完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
