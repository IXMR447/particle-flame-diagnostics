r"""用自训的火焰分割模型生成火焰掩码（标签图）。

不使用附件材料里的火焰分割代码。火焰掩码原样保留模型输出，
**不会把颗粒像素挖掉**，这样「火焰完全包含颗粒」才有几何意义。

输出每帧一张 uint16 标签图 PNG，像素值 = 火焰实例编号（1..n），
0 为背景。下游对应模块按 png_binary: false 读取。

用法:
    python pipeline/gen_flames_yolo.py \
        --model D:\AI\111\runs\segment\runs\flame_seg_111\weights\best.pt \
        --images D:\网盘\to_y\颗粒检测与追踪\data\图片2 \
        --output pipeline\output\02_flames\图片2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMG_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def imread_unicode(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def imwrite_unicode(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise RuntimeError(f"编码失败: {path}")
    buf.tofile(str(path))


def natural_key(p: Path):
    import re
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", p.name)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.3,
                    help="NMS IoU。默认 0.3 抑制同一团火焰被重复检出")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    src = Path(args.images)
    dst = Path(args.output)
    dst.mkdir(parents=True, exist_ok=True)

    files = sorted((p for p in src.iterdir()
                    if p.suffix.lower() in IMG_EXTS), key=natural_key)
    if not files:
        raise SystemExit(f"{src} 里没有图片")

    model = YOLO(args.model)
    total = 0
    empty = 0

    for f in files:
        # retina_masks：掩码直接按原图尺寸输出。否则得到的是含 letterbox
        # 填充的推理分辨率掩码，直接 resize 到原图会产生竖直方向错位。
        res = model.predict(str(f), conf=args.conf, iou=args.iou,
                            imgsz=args.imgsz, device=args.device,
                            retina_masks=True, verbose=False)[0]
        h, w = res.orig_shape
        label = np.zeros((h, w), dtype=np.uint16)

        if res.masks is not None and len(res.masks) > 0:
            masks = res.masks.data.cpu().numpy()
            areas = [(m > 0.5).sum() for m in masks]
            # 大面积先画、小面积后画，避免小目标被大掩码覆盖掉
            order = np.argsort(areas)[::-1]
            for new_id, idx in enumerate(order, start=1):
                m = masks[idx] > 0.5
                label[m] = new_id
                total += 1
        else:
            empty += 1

        imwrite_unicode(dst / f"{f.stem}.png", label)

    print(f"帧数: {len(files)}  火焰实例: {total}  无火焰帧: {empty}")
    print(f"输出: {dst}")


if __name__ == "__main__":
    main()
