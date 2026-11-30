r"""诊断：看 mask 的原始概率图（阈值化之前），尾部到底是「没信号」还是「信号没过阈值」。

用法:
    python diag_mask_prob.py 000290.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

MODEL = r"D:\AI\新增数据_训练\runs\segment\runs\flame_seg_new\weights\best.pt"
SRC = Path(r"D:\AI\新增数据_frames")
OUT = Path(r"D:\AI\新增数据_训练\crops")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "000290.png"
    path = SRC / name

    model = YOLO(MODEL)
    r = model.predict(str(path), conf=0.25, iou=0.3, imgsz=640,
                      device="cpu", verbose=False)[0]
    if r.masks is None or len(r.masks) == 0:
        print("没有检出")
        return

    h, w = r.orig_img.shape[:2]
    areas = [int((cv2.resize(m, (w, h)) > 0.5).sum())
             for m in r.masks.data.cpu().numpy()]
    bi = int(np.argmax(areas))
    prob = cv2.resize(r.masks.data.cpu().numpy()[bi], (w, h),
                      interpolation=cv2.INTER_LINEAR)

    box = r.boxes.xyxy[bi].cpu().numpy().astype(int)
    x0, y0, x1, y1 = box

    # 沿纵向，框内每一行的最大概率值，看概率怎么随 y 衰减
    print(f"框: y:[{y0},{y1}]  框下方 60px 内逐行最大概率:")
    for y in range(y1, min(h, y1 + 60), 5):
        row = prob[y, max(0, x0 - 10):min(w, x1 + 10)]
        print(f"  y={y:>4}  max_prob={row.max():.3f}")

    # 热力图可视化：概率图伪彩 + 原图叠加
    heat = (np.clip(prob, 0, 1) * 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    base = cv2.cvtColor(r.orig_img, cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    blend = cv2.addWeighted(base, 0.5, heat_color, 0.5, 0)

    pad = 60
    cy0, cy1 = max(0, y0 - 20), min(h, y1 + pad)
    cx0, cx1 = max(0, x0 - 20), min(w, x1 + 20)
    crop = blend[cy0:cy1, cx0:cx1]

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"mask_prob_{Path(name).stem}.png"
    ok, enc = cv2.imencode(".png", crop)
    out_path.write_bytes(enc.tobytes())
    print(f"概率热力图已存: {out_path}")


if __name__ == "__main__":
    main()
