import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from combustion_vision.flame_utils import estimate_background
from combustion_vision.io_utils import imread_unicode, imwrite_unicode, list_images


def main():
    parser = argparse.ArgumentParser(description="Flatten the static top-bottom illumination gradient in a dataset.")
    parser.add_argument("--dataset", default="图片1", help="Dataset folder under data/ to flatten.")
    parser.add_argument("--output", default=None, help="Output folder. Default: data/<dataset>_flat.")
    parser.add_argument("--percentile", type=int, default=50, help="Percentile for background estimation (50 = median).")
    parser.add_argument("--relevel", type=int, default=None, help="Reference background level (default: a dark level = low percentile of background). Pass 0 for a pure black background.")
    parser.add_argument("--relevel-percentile", type=int, default=10, help="Percentile of the background used as the dark reference when --relevel is not given.")
    parser.add_argument("--step", type=int, default=None, help="Subsample step for background estimation.")
    parser.add_argument("--ext", default=".bmp", help="Output extension (.bmp or .png).")
    args = parser.parse_args()

    src = args.dataset if os.path.isdir(args.dataset) else os.path.join("data", args.dataset)
    if not os.path.isdir(src):
        raise FileNotFoundError(f"Dataset not found: {src}")

    out = args.output or os.path.join("data", f"{args.dataset}_flat")
    os.makedirs(out, exist_ok=True)

    images = list_images(src)
    step = args.step or max(1, len(images) // 60)
    print(f"Estimating background from {len(images)} images (step={step}, percentile={args.percentile}) ...")
    bg = estimate_background(images, src, step=step, percentile=args.percentile)
    if bg is None:
        raise RuntimeError("Background estimation failed.")

    offset = args.relevel if args.relevel is not None else float(np.percentile(bg, args.relevel_percentile))
    print(f"Background: top mean={bg[:60].mean():.1f}, bottom mean={bg[360:].mean():.1f}, global mean={bg.mean():.1f}")
    print(f"Re-level reference (dark background): {offset:.1f}")

    for i, filename in enumerate(images, 1):
        bgr = imread_unicode(os.path.join(src, filename), cv2.IMREAD_COLOR)
        flat = np.clip(bgr.astype(np.float32) - bg[..., None] + offset, 0, 255).astype(np.uint8)
        out_path = os.path.join(out, os.path.splitext(filename)[0] + args.ext)
        imwrite_unicode(out_path, flat)
        if i % 20 == 0 or i == len(images):
            print(f"  [{i}/{len(images)}] {filename}")

    print(f"Done. Wrote {len(images)} images to {out}")


if __name__ == "__main__":
    main()
