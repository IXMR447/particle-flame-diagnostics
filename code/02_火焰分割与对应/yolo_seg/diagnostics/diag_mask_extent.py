r"""诊断：检出 mask 下边界和原图实际亮度范围对比。

把 mask 轮廓画在原图上，并且在框下方多留一截 padding，
看看模型框住的下边界，和肉眼看到的火焰实际下边界差多少。

用法:
    python diag_mask_extent.py 000290.png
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

    img = r.orig_img.copy()
    overlay = img.copy()

    if r.masks is None or len(r.masks) == 0:
        print("没有检出任何 mask")
        return

    h, w = img.shape[:2]
    for i, m in enumerate(r.masks.data.cpu().numpy()):
        mask = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        ys, xs = np.where(mask > 0.5)
        if len(ys) == 0:
            continue
        conf = float(r.boxes.conf[i])
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        print(f"#{i} conf={conf:.3f}  mask 边界 "
              f"x:[{x0},{x1}] y:[{y0},{y1}]（y 越大越靠下）")

        contours, _ = cv2.findContours((mask > 0.5).astype(np.uint8),
                                       cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 255, 0), 1)

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"mask_overlay_{Path(name).stem}.png"
    ok, enc = cv2.imencode(".png", overlay)
    out_path.write_bytes(enc.tobytes())
    print(f"叠图已存: {out_path}")

    # 额外存一张放大裁剪图：以最大那个 mask 为中心，下方多留 60px
    areas = [int((m > 0.5).sum()) for m in
             [cv2.resize(mm, (w, h)) for mm in r.masks.data.cpu().numpy()]]
    bi = int(np.argmax(areas))
    box = r.boxes.xyxy[bi].cpu().numpy().astype(int)
    x0, y0, x1, y1 = box
    pad_x, pad_bottom, pad_top = 40, 80, 30
    cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_top)
    cx1, cy1 = min(w, x1 + pad_x), min(h, y1 + pad_bottom)
    crop = overlay[cy0:cy1, cx0:cx1]
    crop_path = OUT / f"mask_zoom_{Path(name).stem}.png"
    ok, enc = cv2.imencode(".png", crop)
    crop_path.write_bytes(enc.tobytes())
    print(f"放大裁剪（下方多留 {pad_bottom}px）: {crop_path}")


if __name__ == "__main__":
    main()
