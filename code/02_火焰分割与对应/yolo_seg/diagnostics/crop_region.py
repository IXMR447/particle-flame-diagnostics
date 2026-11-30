import sys
from pathlib import Path

import cv2
import numpy as np

SRC = Path(r"D:\AI\新增数据_frames")
OUT = Path(r"D:\AI\新增数据_训练\crops")

name, x0, y0, x1, y1, tag = sys.argv[1:7]
x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)

buf = np.fromfile(str(SRC / name), dtype=np.uint8)
img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
pad = 25
h, w = img.shape[:2]
crop = img[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]

OUT.mkdir(parents=True, exist_ok=True)
out = OUT / f"{tag}.png"
ok, enc = cv2.imencode(".png", crop)
out.write_bytes(enc.tobytes())
print(out)
