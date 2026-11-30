import json
from pathlib import Path
import cv2
import numpy as np

src = Path(r"D:\AI\新增数据_frames")
rows = []
for jf in sorted(src.glob("*.json")):
    meta = json.loads(jf.read_text(encoding="utf-8"))
    img_h = meta.get("imageHeight")
    img_w = meta.get("imageWidth")
    shapes = [sh for sh in meta["shapes"] if sh.get("shape_type") == "polygon"]
    if not shapes:
        rows.append((jf.stem, None, None, None, None, img_h, img_w))
        continue
    for sh in shapes:
        pts = np.array(sh["points"], dtype=np.float32)
        area = cv2.contourArea(pts)
        y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
        touches_top = y_min < 3
        rows.append((jf.stem, area, y_min, y_max, touches_top, img_h, img_w))

rows.sort(key=lambda r: r[0])
for stem, area, ymin, ymax, top, h, w in rows:
    if area is None:
        print(f"{stem}  (无标注/空)")
        continue
    flag = "  <- 贴着画面顶边" if top else ""
    frac_h = (ymax - ymin) / h if h else 0
    print(f"{stem}  面积={area:8.0f}  y范围=[{ymin:.0f},{ymax:.0f}]  高度占比={frac_h:.2f}{flag}")
