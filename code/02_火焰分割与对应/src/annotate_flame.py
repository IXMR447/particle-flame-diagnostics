import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from combustion_vision.annotation import annotate_flames
from combustion_vision.config import PROJECT
from combustion_vision.io_utils import resolve_image_dir


def main():
    parser = argparse.ArgumentParser(description="Manually annotate flame masks.")
    parser.add_argument("source", nargs="?", default=None, help="Image path or image directory.")
    parser.add_argument("--dataset", default=None, help="Dataset folder under data/, or a direct image folder path.")
    parser.add_argument("--out", default=None, help="Mask output directory. Defaults to <image_dir>/gt.")
    parser.add_argument("--start", type=int, default=None, help="Start frame number, inclusive.")
    parser.add_argument("--end", type=int, default=None, help="End frame number, inclusive.")
    args = parser.parse_args()
    source = args.source or resolve_image_dir(PROJECT.image_dir, args.dataset)
    out_dir = args.out or (os.path.join(source, "gt") if os.path.isdir(source) else os.path.join(os.path.dirname(source), "gt"))
    annotate_flames(source, out_dir=out_dir, start=args.start, end=args.end)


if __name__ == "__main__":
    main()
