import argparse
import csv
import os

import cv2
import numpy as np


METHODS = ("candidate", "candidate_sam", "full")


def read_gray(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def write_image(path, image):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, encoded = cv2.imencode(os.path.splitext(path)[1], image)
    if not ok:
        raise RuntimeError(f"Failed to encode {path}")
    encoded.tofile(path)


def load_binary(path, shape=None):
    image = read_gray(path) if os.path.exists(path) else None
    if image is None:
        if shape is None:
            raise FileNotFoundError(path)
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
        # FP/prediction_area is undefined for an empty prediction. Use 0 by
        # convention and retain prediction_area so the case stays explicit.
        "fp_rate": false_positive / pred_area if pred_area else 0.0,
        "prediction_area": pred_area,
        "ground_truth_area": gt_area,
    }


def sequence_jitter(flame_dir):
    files = sorted(f for f in os.listdir(flame_dir) if f.lower().endswith(".png"))
    areas = [int(load_binary(os.path.join(flame_dir, f)).sum()) for f in files]
    changes = [abs(b - a) / max(a, 1) for a, b in zip(areas, areas[1:])]
    return float(np.median(changes)) if changes else 0.0


def color_mask(mask, color):
    panel = np.zeros((*mask.shape, 3), dtype=np.uint8)
    panel[mask] = color
    return panel


def add_label(panel, label):
    result = panel.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(result, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    gt_dir = os.path.join(args.data_dir, "gt")
    gt_files = sorted(f for f in os.listdir(gt_dir) if f.endswith("_mask.png"))
    os.makedirs(args.output_dir, exist_ok=True)

    rows = []
    by_method = {method: [] for method in METHODS}
    for gt_name in gt_files:
        stem = gt_name[:-len("_mask.png")]
        gt = load_binary(os.path.join(gt_dir, gt_name))
        for method in METHODS:
            pred_path = os.path.join(args.results_dir, method, "flames", stem + ".png")
            values = mask_metrics(load_binary(pred_path, gt.shape), gt)
            row = {"method": method, "filename": stem + ".bmp", **values}
            rows.append(row)
            by_method[method].append(values)

    detail_path = os.path.join(args.output_dir, "flame_ablation_per_frame.csv")
    with open(detail_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for method in METHODS:
        values = by_method[method]
        summary.append({
            "method": method,
            "sample_count": len(values),
            "mean_iou": np.mean([v["iou"] for v in values]),
            "mean_dice": np.mean([v["dice"] for v in values]),
            "mean_fp_rate": np.mean([v["fp_rate"] for v in values]),
            "area_jitter": sequence_jitter(os.path.join(args.results_dir, method, "flames")),
        })
    summary_path = os.path.join(args.output_dir, "flame_ablation_table.csv")
    with open(summary_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    ranked = sorted(gt_files, key=lambda name: by_method["full"][gt_files.index(name)]["iou"])
    picks = sorted(set((ranked[0], ranked[len(ranked) // 2], ranked[-1])))
    figure_dir = os.path.join(args.output_dir, "figures")
    for gt_name in picks:
        stem = gt_name[:-len("_mask.png")]
        raw = cv2.imdecode(np.fromfile(os.path.join(args.data_dir, stem + ".bmp"), dtype=np.uint8), cv2.IMREAD_COLOR)
        gt = load_binary(os.path.join(gt_dir, gt_name), raw.shape[:2])
        panels = [add_label(raw, "original"), add_label(color_mask(gt, (255, 255, 255)), "ground truth")]
        for method in METHODS:
            pred = load_binary(os.path.join(args.results_dir, method, "flames", stem + ".png"), raw.shape[:2])
            panels.append(add_label(color_mask(pred, (0, 165, 255)), method))
        write_image(os.path.join(figure_dir, stem + "_comparison.png"), np.hstack(panels))

    print(summary_path)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
