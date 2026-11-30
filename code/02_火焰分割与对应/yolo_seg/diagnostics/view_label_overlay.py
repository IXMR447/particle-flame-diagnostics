r"""把标注多边形直接画在原图上，肉眼检查标注本身画没画到底。

用法:
    python view_label_overlay.py 000018
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SRC = Path(r"D:\AI\新增数据_frames")
OUT = Path(r"D:\AI\新增数据_训练\crops")


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else "000018"
    jf = SRC / f"{stem}.json"
    meta = json.loads(jf.read_text(encoding="utf-8"))

    img_path = SRC / meta["imagePath"]
    buf = np.fromfile(str(img_path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    for sh in meta["shapes"]:
        if sh.get("shape_type") != "polygon":
            continue
        pts = np.array(sh["points"], dtype=np.int32)
        cv2.polylines(img, [pts], True, (0, 0, 255), 2)
        y0, y1 = int(pts[:, 1].min()), int(pts[:, 1].max())
        x0, x1 = int(pts[:, 0].min()), int(pts[:, 0].max())
        pad = 15
        h, w = img.shape[:2]
        cy0, cy1 = max(0, y0 - pad), min(h, y1 + 70)  # 下方多留 70px 看有没有画短
        cx0, cx1 = max(0, x0 - pad), min(w, x1 + pad)
        crop = img[cy0:cy1, cx0:cx1]
        OUT.mkdir(parents=True, exist_ok=True)
        out_path = OUT / f"label_overlay_{stem}.png"
        ok, enc = cv2.imencode(".png", crop)
        out_path.write_bytes(enc.tobytes())
        print(f"已存: {out_path}  (标注 y:[{y0},{y1}], 下方多留70px对照)")


if __name__ == "__main__":
    main()
