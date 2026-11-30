# -*- coding: utf-8 -*-
"""命令行入口: python -m tailflame [analyze|video|all]。"""

import argparse

from . import analyze, video


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="tailflame",
        description="尾焰定量分析(对火焰/颗粒掩码做形态、时序、轨迹、生命周期分析)",
    )
    parser.add_argument(
        "command", nargs="?", default="analyze",
        choices=["analyze", "video", "all"],
        help="analyze=分析并绘图(默认); video=合成视频; all=两者都做",
    )
    args = parser.parse_args(argv)

    if args.command in ("analyze", "all"):
        analyze.main()
    if args.command in ("video", "all"):
        video.main()


if __name__ == "__main__":
    main()
