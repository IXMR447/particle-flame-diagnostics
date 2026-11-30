"""导出 YOLO-seg 分割结果给下游火焰项目：mask（polygon）+ 稳定 track_id + 类别。

这是一个**独立**的导出脚本，不改动 run_pipeline.py 和 config.yaml，只复用它们已有的
检测/跟踪函数，把主流程里被丢弃的两样东西补出来：

1. 每个颗粒的 mask 轮廓（polygon），而不仅是质心/面积/周长；
2. 全部类别（飞溅液滴 + 主体液滴），不做 target_class 过滤。

输出契约（masks.json）：

    {
      "frames": {
        "<图片文件名>": [
          {"track_id": 1, "class_name": "飞溅液滴", "class_id": 0,
           "confidence": 0.72, "polygon": [[x, y], ...]},
          {"track_id": 2, "class_name": "主体液滴", "class_id": 1,
           "confidence": 0.95, "polygon": [[x, y], ...]}
        ]
      }
    }

- polygon 用 YOLO-seg 的原生掩码轮廓，坐标保留 2 位小数（亚像素级，对 cv2.fillPoly 无损失）。
- track_id 是 assign_tracks_motion 的稳定 ID（从 1 起），跨帧同一颗粒 ID 一致。
- 按 frame 文件名对齐（不是 frame_index），避免插值行错位。

用法（在项目根目录）：

    python src/export_masks.py --images "data/图片1" --output "masks_export"

共享参数（conf / imgsz / device / 跟踪与去重参数）仍从 config.yaml 读取，保证与主流程一致。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 让本脚本无论从哪个目录运行都能 import 同目录下的 run_pipeline.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_pipeline import (  # noqa: E402
    assign_tracks_motion,
    config_value,
    link_tracks_across_gaps,
    list_images,
    load_config,
    natural_key,
    parse_bool,
    run_inference,
    suppress_overlapping_detections,
)
from ultralytics import YOLO  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "masks_export"


def serialize_polygon(contour) -> list[list[float]]:
    """把 Detection.contour（形状 (N,1,2) 的 float32）转成 [[x,y], ...]。

    坐标保留 2 位小数：亚像素精度，对下游 cv2.fillPoly 还原 mask 无实际损失，
    同时让 JSON 更小更干净。
    """
    points = contour.reshape(-1, 2)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in points]


def build_masks_payload(detections) -> dict:
    """按 frame 文件名分组，输出 masks.json 的字典结构。"""
    frames: dict[str, list[dict]] = {}
    for det in detections:
        entry = {
            "track_id": int(det.track_id),
            "class_name": str(det.class_name),
            "class_id": int(det.class_id),
            "confidence": float(det.confidence),
            "polygon": serialize_polygon(det.contour),
        }
        frames.setdefault(det.frame, []).append(entry)

    # 帧按自然顺序排序，帧内按 track_id 排序，保证输出确定且易读
    ordered = {
        name: sorted(frames[name], key=lambda e: e["track_id"])
        for name in sorted(frames, key=lambda n: natural_key(Path(n)))
    }
    return {"frames": ordered}


def build_arg_parser(config: dict) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="导出 YOLO-seg 分割 mask + 稳定 track_id + 类别给下游火焰项目。"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML 配置文件路径。")
    parser.add_argument(
        "--images",
        type=Path,
        default=Path(str(config_value(config, "images", "data/组1"))),
        help="连续帧图片所在目录（通常是火焰项目使用的同一批帧）。",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(str(config_value(config, "model", "weights/best.pt"))),
        help="YOLO-seg 模型路径。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="输出目录，masks.json 会写到这里。",
    )
    parser.add_argument("--conf", type=float, default=float(config_value(config, "conf", 0.2)), help="YOLO 置信度阈值。")
    parser.add_argument("--imgsz", type=int, default=int(config_value(config, "imgsz", 1280)), help="YOLO 推理尺寸。")
    parser.add_argument("--device", type=str, default=config.get("device"), help="YOLO 设备，例如 0、cpu、cuda:0。")
    return parser


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    config_args, _ = parser.parse_known_args()
    config = load_config(config_args.config)
    args = build_arg_parser(config).parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}")
    if not args.images.exists():
        raise FileNotFoundError(f"Image folder not found: {args.images}")

    image_paths = list_images(args.images)
    if not image_paths:
        raise FileNotFoundError(f"No images found in: {args.images}")

    # 跟踪/去重参数与主流程保持一致，直接从 config.yaml 读取
    max_track_distance = float(config_value(config, "max_track_distance", 100.0))
    max_track_gap = int(config_value(config, "max_track_gap", 3))
    max_gap_link_distance = float(config_value(config, "max_gap_link_distance", 160.0))
    max_size_ratio = float(config_value(config, "max_size_ratio", 3.0))
    max_color_distance = float(config_value(config, "max_color_distance", 70.0))
    suppress_overlap = parse_bool(config.get("suppress_overlap"), True)
    suppress_iou = float(config_value(config, "suppress_iou", 0.20))
    suppress_center_ratio = float(config_value(config, "suppress_center_ratio", 1.0))

    model = YOLO(str(args.model))
    print(f"Model: {args.model}")
    print(f"Model classes: {model.names}")
    print(f"Images: {args.images} ({len(image_paths)} frames)")
    print(f"Class filter: NONE（导出全部类别）")
    print(f"conf={args.conf}, imgsz={args.imgsz}, device={args.device or 'auto'}")

    # 关键差异：target_class_ids=None，不过滤任何类别
    detections = run_inference(
        model=model,
        image_paths=image_paths,
        target_class_ids=None,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device or None,
    )
    raw_count = len(detections)

    if suppress_overlap:
        detections = suppress_overlapping_detections(
            detections,
            iou_threshold=suppress_iou,
            center_ratio=suppress_center_ratio,
        )

    assign_tracks_motion(
        detections,
        max_distance_px=max_track_distance,
        max_gap=max_track_gap,
        max_size_ratio=max_size_ratio,
        max_color_distance=max_color_distance,
    )
    links_made = link_tracks_across_gaps(
        detections,
        max_gap=max_track_gap,
        max_link_distance_px=max_gap_link_distance,
        max_size_ratio=max_size_ratio,
        max_color_distance=max_color_distance,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    payload = build_masks_payload(detections)
    masks_path = args.output / "masks.json"
    with masks_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    class_counts: dict[str, int] = {}
    for det in detections:
        class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1

    print(f"Detections: {len(detections)} (raw {raw_count}, suppressed {raw_count - len(detections)})")
    print(f"Detections by class: {class_counts}")
    print(f"Track links across gaps: {links_made}")
    print(f"masks.json: {masks_path}")


if __name__ == "__main__":
    main()
