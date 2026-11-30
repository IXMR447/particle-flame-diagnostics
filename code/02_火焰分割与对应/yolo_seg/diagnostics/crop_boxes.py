r"""把一帧上的几个检出框原样抠出来存成小图，方便肉眼辨认误检到底是什么。

用法:
    python crop_boxes.py 000290.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SRC = Path(r"D:\AI\新增数据_frames")
OUT = Path(r"D:\AI\新增数据_训练\crops")

BOXES = [
    (213, 342, 327, 626, "0_左下_可能是真火焰"),
    (731, 27, 847, 278, "1_右上_误检"),
    (624, 0, 732, 245, "2_顶部_误检"),
    (841, 434, 979, 623, "3_右侧_误检"),
]


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "000290.png"
    path = SRC / name
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)

    OUT.mkdir(parents=True, exist_ok=True)
    pad = 20
    for x1, y1, x2, y2, label in BOXES:
        x1p, y1p = max(0, x1 - pad), max(0, y1 - pad)
        x2p, y2p = min(img.shape[1], x2 + pad), min(img.shape[0], y2 + pad)
        crop = img[y1p:y2p, x1p:x2p]
        ok, enc = cv2.imencode(".png", crop)
        (OUT / f"{label}.png").write_bytes(enc.tobytes())
        print(f"{label}: {crop.shape}")


if __name__ == "__main__":
    main()
