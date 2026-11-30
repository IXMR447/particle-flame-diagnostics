"""Supervised flame segmentation and ByteTrack, independent from particle IDs.

Uint16 mask values are frame-local instance labels. F IDs are temporal tracks;
neither label is a particle ID. Gaps in numbered inputs reset the tracker.
"""
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def natural_key(path):
    return [int(v) if v.isdigit() else v.lower() for v in re.split(r"(\d+)", path.name)]


def source_index(path):
    return int(path.stem) if path.stem.isdigit() else None


def sequence_break(previous, current):
    a, b = source_index(previous), source_index(current)
    return a is not None and b is not None and b != a + 1


def write_image(path, image):
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"Cannot encode {path.name}")
    encoded.tofile(str(path))


def pack_labels(masks):
    """Keep original-resolution masks; smaller instances win overlap pixels."""
    if not masks:
        raise ValueError("No masks")
    labels = np.zeros(masks[0].shape, np.uint16)
    for i in sorted(range(len(masks)), key=lambda j: int(masks[j].sum()), reverse=True):
        labels[masks[i]] = i + 1
    return labels


def run(cfg, job_dir):
    from ultralytics import YOLO
    p = cfg["params"]
    model_path = Path(cfg.get("weights_flame") or p.get("weights_flame") or "")
    if not model_path.is_file():
        raise ValueError("请选择火焰专用分割模型，不能使用颗粒模型代替")
    model = YOLO(str(model_path))
    if model.task != "segment":
        raise ValueError("火焰模型必须是实例分割模型")
    print(f"火焰模型：{model_path.name}，类别：{model.names}；追踪：ByteTrack", flush=True)
    images_dir = Path(cfg["dataset_dir"])
    images = sorted([f for f in images_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS], key=natural_key)
    if int(p.get("limit") or 0):
        images = images[:int(p["limit"])]
    if not images:
        raise ValueError("没有原始输入图片")
    out = Path(job_dir) / "stage2"
    for folder in ("flames", "combined"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    metadata_path = images_dir / "sequence_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    instances, frame_rows = [], []
    tracks, next_id, segment, breaks = {}, 1, 0, []
    manifest = {}
    device = None if p.get("device", "auto") == "auto" else p["device"]
    for index, path in enumerate(images):
        if index and sequence_break(images[index - 1], path):
            segment += 1
            breaks.append({"previous": images[index - 1].name, "next": path.name})
            for tracker in getattr(model.predictor, "trackers", []):
                tracker.reset()
        image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取图片：{path.name}")
        result = model.track(image, persist=True, tracker="bytetrack.yaml",
                             conf=float(p.get("flame_conf", .25)), iou=float(p.get("flame_iou", .3)),
                             imgsz=int(p.get("flame_imgsz", 640)), device=device,
                             retina_masks=True, verbose=False)[0]
        masks = []
        if result.masks is not None:
            for raw in result.masks.data.cpu().numpy():
                if raw.shape != image.shape[:2]:
                    raise RuntimeError("Mask alignment mismatch; refusing to stretch letterboxed masks")
                masks.append(raw > .5)
        labels = pack_labels(masks) if masks else np.zeros(image.shape[:2], np.uint16)
        write_image(out / "flames" / f"{path.stem}.png", labels)
        frame = image.copy()
        tinted = frame.copy()
        tinted[labels > 0] = (60, 120, 255)
        frame = cv2.addWeighted(frame, .78, tinted, .22, 0)
        raw_ids = result.boxes.id.int().cpu().tolist() if result.boxes is not None and result.boxes.id is not None else []
        frame_instances = []
        for local, mask in enumerate(masks, 1):
            raw_id = raw_ids[local - 1] if raw_ids else None
            tid = None
            if raw_id is not None:
                key = (segment, raw_id)
                if key not in tracks:
                    tracks[key] = next_id
                    next_id += 1
                tid = tracks[key]
            visible = labels == local
            contours, _ = cv2.findContours(visible.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame, contours, -1, (60, 120, 255), 2)
            moments = cv2.moments(mask.astype(np.uint8))
            cx = moments["m10"] / moments["m00"] if moments["m00"] else 0
            cy = moments["m01"] / moments["m00"] if moments["m00"] else 0
            label_text = f"F{tid}" if tid is not None else f"untracked {local}"
            xy = (max(0, min(image.shape[1]-100, round(cx))), max(75, round(cy)))
            cv2.putText(frame, label_text, xy, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, label_text, xy, cv2.FONT_HERSHEY_SIMPLEX, .55, (100, 210, 255), 1, cv2.LINE_AA)
            row = dict(filename=path.name, frame_index=index, source_frame_index=source_index(path),
                       segment=segment, instance_id=local, flame_track_id=tid,
                       confidence=round(float(result.boxes.conf[local-1]), 5),
                       flame_area=int(mask.sum()), label_area=int(visible.sum()),
                       xc_px=round(cx, 3), yc_px=round(cy, 3), particle_id="",
                       association_status="not_associated")
            instances.append(row)
            frame_instances.append(row)
        write_image(out / "combined" / f"{path.stem}.png", frame)
        frame_rows.append(dict(filename=path.name, frame_index=index, source_frame_index=source_index(path),
                               flame_area=int((labels > 0).sum()), has_flame=int(bool(masks)),
                               instance_count=len(masks), association_status="not_associated"))
        manifest[path.name] = frame_instances
        print(f"@@PROGRESS {index+1} {len(images)}", flush=True)
    fields = ["filename", "frame_index", "source_frame_index", "segment", "instance_id", "flame_track_id",
              "confidence", "flame_area", "label_area", "xc_px", "yc_px", "particle_id", "association_status"]
    for filename, data, columns in (("flame_instances.csv", instances, fields),
                                    ("flame_frames.csv", frame_rows, list(frame_rows[0]))):
        with (out / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(data)
    (out / "flame_tracks.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    summary = dict(backend="yolo_seg_bytetrack", model=model_path.name, classes=model.names,
                   frames=len(images), detections=len(instances), tracks=len(tracks),
                   empty_frames=sum(not r["has_flame"] for r in frame_rows),
                   max_flame_area=max(r["flame_area"] for r in frame_rows),
                   sequence_contiguous=not breaks and metadata.get("sequence_kind") != "annotated_sparse_subset", sequence_breaks=breaks,
                   particle_association=False, training_overlap=metadata.get("training_overlap", False),
                   validation_kind="运行验证，非独立精度评估", input_metadata=metadata,
                   mask_format="uint16; frame-local instance labels; 0=background",
                   warning="F为独立火焰追踪ID，与颗粒P ID无对应关系；缺帧处重置追踪；预测掩码不挖除颗粒像素。")
    (out / "flame_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
