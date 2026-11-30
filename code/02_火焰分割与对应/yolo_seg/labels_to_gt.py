r"""X-AnyLabeling 多边形标注 -> 平台评估页使用的 GT 掩码。

输出格式与 platform/engine/evaluate.py 约定一致：
    <gt目录>/<帧名>_mask.png     0/255 二值图，与原图同尺寸
    <gt目录>/split.json          每帧属于训练集还是验证集

划分规则与 json2yolo.py 完全相同（按文件名排序，末尾 val_ratio 比例为验证集，
空标注帧不进入数据集），因此 split.json 能如实反映模型训练时见过哪些帧。
shapes 为空的 json 视为"未标注"而不是"无火焰"，不生成 GT，避免空预测白拿满分。

用法:
    python labels_to_gt.py <标注所在目录> <gt输出目录>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".bmp", ".png", ".jpg", ".jpeg"}


def polygons_to_mask(meta: dict) -> np.ndarray | None:
    h, w = int(meta["imageHeight"]), int(meta["imageWidth"])
    mask = np.zeros((h, w), np.uint8)
    drawn = 0
    for shape in meta.get("shapes") or []:
        if shape.get("shape_type") != "polygon" or len(shape.get("points") or []) < 3:
            continue
        points = np.array([[min(max(float(x), 0), w - 1), min(max(float(y), 0), h - 1)]
                           for x, y in shape["points"]], np.float32)
        cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 255)
        drawn += 1
    return mask if drawn else None


def convert(src: Path, gt_dir: Path, val_ratio: float = 0.2) -> dict:
    src, gt_dir = Path(src), Path(gt_dir)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    paired = [(p, p.with_suffix(".json")) for p in files if p.with_suffix(".json").exists()]
    if not paired:
        raise ValueError(f"{src} 里没有找到与图片同名的 json 标注")
    n_val = max(1, int(round(len(paired) * val_ratio)))
    split_idx = len(paired) - n_val

    gt_dir.mkdir(parents=True, exist_ok=True)
    splits, skipped = {}, []
    for i, (image_path, json_path) in enumerate(paired):
        mask = polygons_to_mask(json.loads(json_path.read_text(encoding="utf-8")))
        if mask is None:
            skipped.append(image_path.stem)
            continue
        ok, encoded = cv2.imencode(".png", mask)
        if not ok:
            raise RuntimeError(f"编码失败：{image_path.stem}")
        encoded.tofile(str(gt_dir / f"{image_path.stem}_mask.png"))
        splits[image_path.stem] = "val" if i >= split_idx else "train"

    record = {
        "source": "X-AnyLabeling polygon",
        "split_rule": f"json2yolo.py: sorted by filename, last {n_val} of {len(paired)} labelled files are val",
        "splits": splits,
        "skipped_empty": skipped,
    }
    (gt_dir / "split.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="标注所在目录（图片与同名 json）")
    ap.add_argument("dst", type=Path, help="GT 输出目录，通常是 <数据集目录>/gt")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    args = ap.parse_args()
    record = convert(args.src, args.dst, args.val_ratio)
    counts = {k: sum(v == k for v in record["splits"].values()) for k in ("train", "val")}
    print(f"GT 掩码：train {counts['train']} 张 | val {counts['val']} 张 | "
          f"空标注跳过 {len(record['skipped_empty'])} 张 -> {args.dst}")


if __name__ == "__main__":
    main()
