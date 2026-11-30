import cv2
import numpy as np
from pathlib import Path

src = Path(r"D:\AI\新增数据_frames\000043.png")
buf = np.fromfile(str(src), dtype=np.uint8)
img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
if img.ndim == 2:
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

boxes = [
    (287, 373, 393, 530, "0", (0, 0, 255)),
    (246, 232, 380, 403, "1", (0, 255, 0)),
    (331, 502, 419, 606, "2", (255, 0, 0)),
]
for x0, y0, x1, y1, label, c in boxes:
    cv2.rectangle(img, (x0, y0), (x1, y1), c, 2)
    cv2.putText(img, label, (x0, max(0, y0 - 8)),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)

out = Path(r"D:\AI\新增数据_训练\crops\full_frame_marked_000043.png")
ok, enc = cv2.imencode(".png", img)
out.write_bytes(enc.tobytes())
print(out)
