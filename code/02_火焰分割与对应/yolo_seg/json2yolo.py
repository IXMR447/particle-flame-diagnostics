r"""X-AnyLabeling 多边形标注 -> YOLO11-seg 数据集。

只处理「新增数据_frames」这一批新视频帧的标注，不合并任何其它数据集。
独立脚本，不依赖、不修改任何其它项目的代码。

用法:
    python json2yolo.py D:\AI\新增数据_frames D:\AI\新增数据_训练\dataset
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".bmp", ".png", ".jpg", ".jpeg"}


def imread_bgr(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"无法读取 {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def save_png(img: np.ndarray, dst: Path) -> None:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"编码失败 {dst}")
    buf.tofile(str(dst))


def polygons_to_lines(meta: dict) -> list:
    h, w = meta["imageHeight"], meta["imageWidth"]
    lines = []
    for sh in meta["shapes"]:
        if sh.get("shape_type") != "polygon" or len(sh["points"]) < 3:
            continue
        pts = [(min(max(float(x), 0), w), min(max(float(y), 0), h))
               for x, y in sh["points"]]
        lines.append("0 " + " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in pts))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="标注所在目录（新增数据_frames）")
    ap.add_argument("dst", type=Path, help="数据集输出目录")
    ap.add_argument("--val-ratio", type=float, default=0.2,
                    help="验证集比例，取序列末尾的连续帧")
    ap.add_argument("--label", default="flame")
    args = ap.parse_args()

    files = sorted(p for p in args.src.iterdir() if p.suffix.lower() in IMG_EXTS)
    paired = [(p, p.with_suffix(".json")) for p in files
              if p.with_suffix(".json").exists()]
    if not paired:
        raise SystemExit(f"{args.src} 里没有找到与图片同名的 json 标注")

    n_val = max(1, int(round(len(paired) * args.val_ratio)))
    split_idx = len(paired) - n_val

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (args.dst / sub).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    skipped_empty = 0
    total_polys = 0
    for i, (img_path, json_path) in enumerate(paired):
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        lines = polygons_to_lines(meta)
        if not lines:
            skipped_empty += 1
            continue

        split = "val" if i >= split_idx else "train"
        save_png(imread_bgr(img_path), args.dst / f"images/{split}/{img_path.stem}.png")
        (args.dst / f"labels/{split}/{img_path.stem}.txt").write_text(
            "\n".join(lines), encoding="utf-8")
        counts[split] += 1
        total_polys += len(lines)

    (args.dst / "data.yaml").write_text(
        f"path: {args.dst.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"names:\n  0: {args.label}\n",
        encoding="utf-8")

    print(f"train {counts['train']} 张 | val {counts['val']} 张 | "
          f"多边形 {total_polys} 个 | 空标注跳过 {skipped_empty} 张")


if __name__ == "__main__":
    main()
