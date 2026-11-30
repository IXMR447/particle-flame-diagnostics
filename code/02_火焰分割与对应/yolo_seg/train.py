r"""训练 YOLO11-seg 火焰分割模型 —— 只用「新增数据_frames」这批新数据。

默认从平台已收录的 flame_seg_new_best.pt 继续微调（迁移学习），
不是随机初始化重新训练——只有 23 张训练图，从头训大概率学不出东西。
如果确实想从头训，传 --model yolo11n-seg.pt。

数据不与图片1/图片2/111 项目合并，这是一次完全独立的训练。

用法:
    python train.py --data dataset/data.yaml
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

DEFAULT_PRETRAINED = str(
    Path(__file__).resolve().parents[3] / "platform" / "models" / "flame_seg_new_best.pt"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument(
        "--model",
        default=(
            DEFAULT_PRETRAINED
            if Path(DEFAULT_PRETRAINED).exists()
            else "yolo11n-seg.pt"
        ),
    )
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="cpu 或 0")
    ap.add_argument("--name", default="flame_seg_new")
    ap.add_argument("--patience", type=int, default=20)
    args = ap.parse_args()

    print(f"使用基础权重: {args.model}")
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=2,
        patience=args.patience,
        project="runs",
        name=args.name,
    )


if __name__ == "__main__":
    main()
