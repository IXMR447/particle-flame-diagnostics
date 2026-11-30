r"""诊断脚本：打印单张图每个检出框的坐标、置信度、面积，并标出 track_id。

用来判断误检能不能靠提高 conf 阈值滤掉。

用法:
    python diag_boxes.py 000290.png
"""
import sys
from pathlib import Path

from ultralytics import YOLO

MODEL = r"D:\AI\新增数据_训练\runs\segment\runs\flame_seg_new\weights\best.pt"
SRC = Path(r"D:\AI\新增数据_frames")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "000290.png"
    path = SRC / name
    if not path.exists():
        raise SystemExit(f"找不到 {path}")

    model = YOLO(MODEL)
    r = model.predict(str(path), conf=0.05, iou=0.3, imgsz=640,
                      device="cpu", verbose=False)[0]

    boxes = [] if r.boxes is None else r.boxes.xyxy.cpu().numpy()
    confs = [] if r.boxes is None else r.boxes.conf.cpu().numpy()

    print(f"{name}  conf=0.05 时共检出 {len(boxes)} 个（正常跑用的是 conf=0.25）")
    print(f"{'#':>2} {'conf':>6} {'面积(px)':>10}  坐标")
    order = confs.argsort()[::-1] if len(confs) else []
    for i in order:
        b, c = boxes[i], confs[i]
        w, h = b[2] - b[0], b[3] - b[1]
        print(f"{i:>2} {c:>6.3f} {w * h:>10.0f}  "
              f"({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f})")


if __name__ == "__main__":
    main()
