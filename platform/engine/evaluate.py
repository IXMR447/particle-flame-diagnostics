# -*- coding: utf-8 -*-
"""评估页的计算后端：审计数据完整性、轨迹质量、火焰时序稳定性，
以及（当数据集提供人工标注时）IoU / Dice 精度评估。

刻意独立于 run_job.py：评估是对「已有产物」的只读分析，不需要跑一次新诊断，
随时可在评估页点"重新计算"。指标定义直接复用项目自带的
02_火焰分割与对应/experiment/scripts/evaluate_flame_masks.py，
保证和技术说明书里写的口径一致。

GT 标注格式（与 combustion_vision.flame_utils.load_gt_masks 一致）：
    <数据集目录>/gt/<帧名不含扩展名>_mask.png   （0/255 二值图，与原图同尺寸）
没有这个目录时，精度评估这一块会明确报告"未提供标注"，不会编造数字。
"""

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

IMAGE_EXTS = (".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff")


def say(message):
    print(message, file=sys.stderr, flush=True)


def load_binary(path, shape=None):
    image = None
    if path and os.path.isfile(path):
        data = np.fromfile(path, dtype=np.uint8)
        # IMREAD_GRAYSCALE rescales uint16 instance labels (1..n) to 0.
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if image is not None and image.ndim == 3:
            image = image.max(axis=2)
    if image is None:
        if shape is None:
            return None
        return np.zeros(shape, dtype=bool)
    if shape is not None and image.shape != shape:
        image = cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return image > 0


def mask_metrics(pred, gt):
    intersection = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    pred_area = int(pred.sum())
    gt_area = int(gt.sum())
    false_positive = int(np.logical_and(pred, ~gt).sum())
    return {
        "iou": intersection / union if union else 1.0,
        "dice": 2 * intersection / (pred_area + gt_area) if pred_area + gt_area else 1.0,
        "fp_rate": false_positive / pred_area if pred_area else 0.0,
        "pred_area": pred_area,
        "gt_area": gt_area,
    }


def list_dataset_frames(dataset_dir):
    if not os.path.isdir(dataset_dir):
        return []
    return sorted(f for f in os.listdir(dataset_dir) if f.lower().endswith(IMAGE_EXTS))


def eval_stage1(job_dir):
    stage1_dir = os.path.join(job_dir, "stage1")
    csv_path = os.path.join(stage1_dir, "result.csv")
    if not os.path.isfile(csv_path):
        return {"available": False}

    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig", newline="")))
    if not rows:
        return {"available": True, "total_rows": 0, "track_count": 0,
                "real_rows": 0, "interpolated_rows": 0, "quality_counts": {}}

    total = len(rows)
    interpolated = sum(1 for r in rows if str(r.get("interpolated")).lower() in ("true", "1"))
    tracks = {}
    for row in rows:
        tid = row.get("track_id")
        if tid and tid not in tracks:
            tracks[tid] = row.get("track_quality") or "unknown"
    counts = {}
    for quality in tracks.values():
        counts[quality] = counts.get(quality, 0) + 1

    return {
        "available": True,
        "total_rows": total,
        "real_rows": total - interpolated,
        "interpolated_rows": interpolated,
        "track_count": len(tracks),
        "quality_counts": counts,
    }


def eval_stage2(job_dir, dataset_dir):
    stage2_dir = os.path.join(job_dir, "stage2")
    flames_dir = os.path.join(stage2_dir, "flames")
    corr_path = os.path.join(stage2_dir, "correspondence.csv")
    supervised = os.path.isfile(os.path.join(stage2_dir, "flame_frames.csv"))
    if supervised:
        corr_path = os.path.join(stage2_dir, "flame_frames.csv")
    summary_path = os.path.join(stage2_dir, "flame_summary.json")
    flame_summary = json.load(open(summary_path, encoding="utf-8")) if os.path.isfile(summary_path) else {}
    if not os.path.isdir(flames_dir):
        return {"available": False}

    dataset_frames = list_dataset_frames(dataset_dir)
    corr_frames = set()
    corr_rows = 0
    if os.path.isfile(corr_path):
        for row in csv.DictReader(open(corr_path, encoding="utf-8-sig", newline="")):
            corr_rows += 1
            corr_frames.add(row.get("filename"))
    missing = [f for f in dataset_frames if f not in corr_frames] if dataset_frames else []

    flame_files = sorted(f for f in os.listdir(flames_dir) if f.lower().endswith(".png"))
    area_series = []
    for name in flame_files:
        mask = load_binary(os.path.join(flames_dir, name))
        area_series.append({"frame": os.path.splitext(name)[0], "area": int(mask.sum()) if mask is not None else 0})

    areas = [item["area"] for item in area_series]
    pairs = [(a, b) for a, b in zip(area_series, area_series[1:])
             if not (a["frame"].isdigit() and b["frame"].isdigit()) or int(b["frame"]) == int(a["frame"]) + 1]
    jitter_values = [abs(b["area"] - a["area"]) / max(a["area"], 1) for a, b in pairs]
    max_jump = None
    if jitter_values:
        jump_index = int(np.argmax(jitter_values))
        max_jump = {
            "from": pairs[jump_index][0]["frame"],
            "to": pairs[jump_index][1]["frame"],
            "ratio": round(jitter_values[jump_index], 3),
        }

    return {
        "available": True,
        "record_kind": "flame_frames" if supervised else "correspondence",
        "sequence_contiguous": flame_summary.get("sequence_contiguous", True),
        "training_overlap": flame_summary.get("training_overlap", False),
        "particle_association": flame_summary.get("particle_association"),
        "input_frames": len(dataset_frames),
        "flame_mask_files": len(flame_files),
        "correspondence_rows": corr_rows,
        "correspondence_frames": len(corr_frames),
        "missing_count": len(missing),
        "missing_frames": missing[:30],
        "area_series": area_series,
        "mean_area": round(float(np.mean(areas)), 1) if areas else 0.0,
        "max_area": int(np.max(areas)) if areas else 0,
        "area_jitter_median": round(float(np.median(jitter_values)), 3) if jitter_values else 0.0,
        "area_max_jump": max_jump,
    }


def eval_gt(job_dir, dataset_dir, use_gt_as_input):
    gt_dir = os.path.join(dataset_dir, "gt")
    if not os.path.isdir(gt_dir):
        return {"available": False}
    gt_files = sorted(f for f in os.listdir(gt_dir) if f.lower().endswith("_mask.png"))
    if not gt_files:
        return {"available": False}

    split_path = os.path.join(gt_dir, "split.json")
    splits = json.load(open(split_path, encoding="utf-8")).get("splits", {}) if os.path.isfile(split_path) else {}

    flames_dir = os.path.join(job_dir, "stage2", "flames")
    processed = processed_stems(job_dir)
    rows = []
    matched = 0
    for name in gt_files:
        stem = name[:-len("_mask.png")]
        pred_path = os.path.join(flames_dir, stem + ".png")
        if os.path.isfile(pred_path):
            matched += 1
        elif processed is not None and stem not in processed:
            continue  # 帧未参与本次推理（如设置了 limit），不能按空预测计分
        gt = load_binary(os.path.join(gt_dir, name))
        pred = load_binary(pred_path, shape=gt.shape)
        values = mask_metrics(pred, gt)
        rows.append({"frame": stem, "split": splits.get(stem, ""), **values})

    if not rows:
        return {"available": True, "gt_frame_count": len(gt_files), "matched_count": 0, "rows": [],
                "summary": None, "split_summary": {}, "used_gt_as_input_warning": bool(use_gt_as_input)}
    return {
        "available": True,
        "gt_frame_count": len(gt_files),
        "matched_count": matched,
        "rows": rows,
        "summary": summarize_metrics(rows),
        "split_summary": {key: summarize_metrics([r for r in rows if r["split"] == key])
                          for key in ("train", "val") if any(r["split"] == key for r in rows)},
        "used_gt_as_input_warning": bool(use_gt_as_input),
    }


def processed_stems(job_dir):
    for name in ("flame_frames.csv", "correspondence.csv"):
        path = os.path.join(job_dir, "stage2", name)
        if os.path.isfile(path):
            with open(path, encoding="utf-8-sig", newline="") as handle:
                return {os.path.splitext(r.get("filename") or "")[0] for r in csv.DictReader(handle)}
    return None


def summarize_metrics(rows):
    return {
        "count": len(rows),
        "mean_iou": round(float(np.mean([r["iou"] for r in rows])), 3),
        "mean_dice": round(float(np.mean([r["dice"] for r in rows])), 3),
        "mean_fp_rate": round(float(np.mean([r["fp_rate"] for r in rows])), 3),
        "empty_pred_count": sum(1 for r in rows if r["pred_area"] == 0),
        "empty_gt_count": sum(1 for r in rows if r["gt_area"] == 0),
    }


def eval_reference(job_dir, dataset_dir):
    """与数据提供方交付的掩码逐帧对比：同一模型应复现同样的分割，用于验证平台接入是否正确。"""
    ref_dir = os.path.join(dataset_dir, "reference", "flames")
    flames_dir = os.path.join(job_dir, "stage2", "flames")
    if not os.path.isdir(ref_dir) or not os.path.isdir(flames_dir):
        return {"available": False}
    rows = []
    for name in sorted(f for f in os.listdir(flames_dir) if f.lower().endswith(".png")):
        ref_path = os.path.join(ref_dir, name)
        if not os.path.isfile(ref_path):
            continue
        ref = load_binary(ref_path)
        pred = load_binary(os.path.join(flames_dir, name), shape=ref.shape)
        values = mask_metrics(pred, ref)
        rows.append({"frame": os.path.splitext(name)[0], "iou": values["iou"],
                     "pred_area": values["pred_area"], "ref_area": values["gt_area"]})
    if not rows:
        return {"available": False}
    ious = [r["iou"] for r in rows]
    return {
        "available": True,
        "frame_count": len(rows),
        "mean_iou": round(float(np.mean(ious)), 3),
        "min_iou": round(float(np.min(ious)), 3),
        "worst": sorted(rows, key=lambda r: r["iou"])[:5],
    }


def evaluate(job_dir, dataset_dir, use_gt_as_input=False):
    return {
        "ok": True,
        "dataset_dir": dataset_dir,
        "stage1": eval_stage1(job_dir),
        "stage2": eval_stage2(job_dir, dataset_dir),
        "gt": eval_gt(job_dir, dataset_dir, use_gt_as_input),
        "reference": eval_reference(job_dir, dataset_dir),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--use-gt-as-input", action="store_true")
    args = parser.parse_args()

    try:
        result = evaluate(args.job, args.dataset, args.use_gt_as_input)
    except Exception as exc:  # noqa: BLE001
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print("@@EVAL " + json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
