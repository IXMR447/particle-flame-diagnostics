"""Sequential WebM composition. Preserve duration using frame-rate resampling.

Research image videos only: audio is intentionally not included.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np


def merge(config):
    fps = config["fps"]
    output = Path(config["output"])
    temporary = output.with_name(".partial_" + output.name)
    writer = None
    width = height = 0
    frames_written = 0
    try:
        for source in config["paths"]:
            capture = cv2.VideoCapture(source)
            try:
                if not capture.isOpened():
                    raise ValueError(f"无法解码视频：{Path(source).name}")
                source_fps = capture.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(source_fps) or source_fps <= 0:
                    raise ValueError(f"缺少有效帧率：{Path(source).name}")
                index = 0
                next_output = 0
                while True:
                    ok, image = capture.read()
                    if not ok:
                        break
                    if writer is None:
                        h, w = image.shape[:2]
                        scale = min(1, 1920 / w, 1080 / h)
                        width, height = max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2)
                        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"VP80"), fps, (width, height))
                        if not writer.isOpened():
                            raise ValueError("此环境没有可用的 WebM / VP8 编码器")
                    # Fit within the first clip's dimensions, letterbox rather than stretch.
                    h, w = image.shape[:2]
                    ratio = min(width / w, height / h)
                    dw, dh = max(1, round(w * ratio)), max(1, round(h * ratio))
                    canvas = np.zeros((height, width, 3), dtype=np.uint8)
                    x, y = (width - dw) // 2, (height - dh) // 2
                    canvas[y:y+dh, x:x+dw] = cv2.resize(image, (dw, dh))
                    end_time = (index + 1) / source_fps
                    while next_output / fps < end_time - 1e-9:
                        writer.write(canvas)
                        frames_written += 1
                        next_output += 1
                        if frames_written > fps * 1800:
                            raise ValueError("合并长度不能超过 30 分钟")
                    index += 1
                if index == 0:
                    raise ValueError(f"视频没有有效帧：{Path(source).name}")
            finally:
                capture.release()
        if writer is not None:
            writer.release()
            writer = None
        if not frames_written:
            raise ValueError("没有可合并的视频帧")
        temporary.replace(output)
    finally:
        if writer is not None:
            writer.release()
        if temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    merge(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
