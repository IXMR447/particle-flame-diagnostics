import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from combustion_vision.io_utils import imread_unicode, imwrite_unicode, list_images


def main():
    parser = argparse.ArgumentParser(description="对平场后的图像做对比度增强（减背景 + 增益）。")
    parser.add_argument("--dataset", default="图片1_flat", help="输入数据集目录（data/ 下或直接路径）")
    parser.add_argument("--output", default=None, help="输出目录，默认 data/<dataset>_enhanced")
    parser.add_argument("--bg-level", type=float, default=25.0, help="背景电平（减去的基准）")
    parser.add_argument("--gain", type=float, default=3.0, help="对比度增益")
    parser.add_argument("--ext", default=".bmp", help="输出格式")
    args = parser.parse_args()

    src = args.dataset if os.path.isdir(args.dataset) else os.path.join("data", args.dataset)
    if not os.path.isdir(src):
        raise FileNotFoundError(f"Dataset not found: {src}")

    out = args.output or os.path.join("data", f"{os.path.basename(src)}_enhanced")
    os.makedirs(out, exist_ok=True)

    images = list_images(src)
    print(f"Enhancing {len(images)} images: bg_level={args.bg_level}, gain={args.gain}")
    for i, filename in enumerate(images, 1):
        bgr = imread_unicode(os.path.join(src, filename), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        enhanced = np.clip((bgr.astype(np.float32) - args.bg_level) * args.gain, 0, 255).astype(np.uint8)
        out_path = os.path.join(out, os.path.splitext(filename)[0] + args.ext)
        imwrite_unicode(out_path, enhanced)
        if i % 50 == 0 or i == len(images):
            print(f"  [{i}/{len(images)}] {filename}")
    print(f"Done. Wrote to {out}")


if __name__ == "__main__":
    main()
