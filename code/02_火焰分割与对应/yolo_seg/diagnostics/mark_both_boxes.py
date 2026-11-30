import cv2
import numpy as np
from pathlib import Path

SRC = Path(r"D:\AI\新增数据_frames\000290.png")
OUT = Path(r"D:\AI\新增数据_训练\crops\full_frame_marked_000290.png")

buf = np.fromfile(str(SRC), dtype=np.uint8)
img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
if img.ndim == 2:
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

boxes = [
    (730, 48, 843, 349, "A_right", (0, 0, 255)),
    (219, 363, 359, 619, "B_left_bottom", (0, 255, 0)),
]
for x0, y0, x1, y1, label, color in boxes:
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 3)
    cv2.putText(img, label, (x0, max(0, y0 - 10)),
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

ok, enc = cv2.imencode(".png", img)
OUT.write_bytes(enc.tobytes())
print(OUT)
