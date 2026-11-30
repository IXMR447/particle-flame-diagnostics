r"""用训练好的火焰分割模型做"分割+追踪"推理（111 项目）。

关键点："追踪"不是训练出来的能力。ByteTrack / BotSort 是在模型逐帧分割结果
之上做的运动关联算法，给同一个火焰目标在连续帧里分配一致的 track ID；
训练阶段只训练了"认出火焰、画轮廓"这一件事，追踪是在推理时套用的，
对应的是 train.py 训出来的同一份权重，不需要单独训练。

用法:
    # 对一个连续帧文件夹做分割+追踪（图片按文件名排序当成一段视频处理）
    python track.py --model runs/flame_seg_111/weights/best.pt --source D:\AI\111\图片2

    # 对视频文件做分割+追踪
    python track.py --model runs/flame_seg_111/weights/best.pt --source some_video.mp4 --tracker botsort.yaml
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="训练好的 .pt 权重路径")
    ap.add_argument(
        "--source", required=True, help="图片文件夹 / 视频文件 / 单张图片"
    )
    ap.add_argument(
        "--tracker",
        default="bytetrack.yaml",
        choices=["bytetrack.yaml", "botsort.yaml"],
    )
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument(
        "--iou",
        type=float,
        default=0.3,
        help="NMS IoU 阈值。默认 0.3 而非 0.7：同一团火焰会被预测成"
        "多个 IoU≈0.56 的重叠框，只有收紧才能压掉重复",
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="track")
    args = ap.parse_args()

    model = YOLO(args.model)
    results = model.track(
        source=args.source,
        tracker=args.tracker,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=True,
        project=args.project,
        name=args.name,
        persist=True,
    )

    for r in results:
        if r.boxes is not None and r.boxes.id is not None:
            ids = r.boxes.id.int().tolist()
            print(f"{r.path}: track_ids={ids}")


if __name__ == "__main__":
    main()
