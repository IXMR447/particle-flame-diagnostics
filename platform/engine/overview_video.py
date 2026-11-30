"""Build one browser-playable overview directly from aligned analysis frames.

Particle polygons and track IDs come from stage1. If stage2 has produced combined
frames, retain its actual flame contours and particle/flame ID annotations.
Never infer a flame boundary from a particle polygon.
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def color(tid):
    return (int(60 + tid * 37 % 195), int(60 + tid * 97 % 195), int(60 + tid * 173 % 195))


def render_frame(image, index, name, instances, history, events, flame_available, independent_flames=False):
    frame = image.copy()
    # Retain a short real-detection trail, without connecting gaps or labelling
    # particles at their stale last position after they disappear.
    for tid, points in history.items():
        tail = [r for r in points if index - 25 <= r[0] <= index]
        for a, b in zip(tail, tail[1:]):
            if b[0] - a[0] == 1:
                cv2.line(frame, a[1], b[1], color(tid), 1, cv2.LINE_AA)
    centers = {}
    for instance in instances:
        polygon = np.asarray(instance.get("polygon", []), np.float32).reshape(-1, 2)
        if len(polygon) < 3:
            continue
        tid = int(instance["track_id"])
        poly = np.round(polygon).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [poly], True, color(tid), 2, cv2.LINE_AA)
        m = cv2.moments(poly)
        point = (round(m["m10"] / m["m00"]), round(m["m01"] / m["m00"])) if m["m00"] else tuple(poly[0, 0])
        centers[str(tid)] = point
        cv2.circle(frame, point, 3, color(tid), -1)
        text = f"P{tid}"
        x = max(0, min(frame.shape[1] - 65, point[0] + 7))
        y = max(66, min(frame.shape[0] - 8, point[1] - 7))
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .46, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .46, color(tid), 1, cv2.LINE_AA)
    active = [e for e in events if e["parent_frame"] <= index <= e["parent_frame"] + e["window_frames"]]
    for event in active:
        origin = (round(event["parent_x_px"]), round(event["parent_y_px"]))
        cv2.drawMarker(frame, origin, (0, 180, 255), cv2.MARKER_CROSS, 16, 2)
        for child in event["children"]:
            point = centers.get(child["track_id"])
            if point:
                cv2.line(frame, origin, point, (0, 180, 255), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 58), (18, 18, 18), -1)
    cv2.putText(frame, f"Frame {index + 1} | {name} | P = particle ID | contour + real track", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, .48, (240, 240, 240), 1, cv2.LINE_AA)
    status = ("Flame: analyzed (orange contour; F = independent flame track)" if independent_flames else
              "Flame: analyzed (red boundary; F ID matches P ID)") if flame_available else "Flame: not analyzed"
    if active:
        e = active[0]
        status += f" | Split candidate P{e['parent_id']} -> {e['child_count']} new tracks"
    cv2.putText(frame, status, (8, 45), cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 210, 255), 1, cv2.LINE_AA)
    return frame


def build_overview(job_dir, config=None):
    job_dir = Path(job_dir)
    cfg = config or json.loads((job_dir / "config.json").read_text(encoding="utf-8"))
    p = cfg["params"]
    images_dir = Path(cfg["dataset_dir"])
    key = lambda path: [int(v) if v.isdigit() else v.lower() for v in re.split(r"(\d+)", path.name)]
    images = sorted([f for f in images_dir.iterdir() if f.suffix.lower() in {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"} and f.is_file()], key=key)
    if int(p.get("limit") or 0) > 0:
        images = images[:int(p["limit"])]
    if not images:
        raise ValueError("没有可生成视频的图像帧")
    particle_path = job_dir / "stage1" / "masks.json"
    payload = json.loads(particle_path.read_text(encoding="utf-8")) if particle_path.is_file() else {}
    masks = payload.get("frames", payload)
    events_path = job_dir / "stage1" / "microexplosion.json"
    events = json.loads(events_path.read_text(encoding="utf-8")) if events_path.is_file() else []
    history = {}
    flame_summary_path = job_dir / "stage2" / "flame_summary.json"
    flame_summary = json.loads(flame_summary_path.read_text(encoding="utf-8")) if flame_summary_path.is_file() else {}
    result = job_dir / "stage1" / "result.csv"
    if result.is_file():
        with result.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("interpolated", "").lower() in ("true", "1"):
                    continue
                tid, idx = int(float(row["track_id"])), int(float(row["frame_index"]))
                xy = (float(row["xc_px"]), float(row["yc_px"]))
                if all(math.isfinite(v) for v in xy):
                    history.setdefault(tid, []).append((idx, (round(xy[0]), round(xy[1]))))
    for points in history.values():
        points.sort()
    output_dir = job_dir / "overview"
    output_dir.mkdir(exist_ok=True)
    output = output_dir / "diagnostic.webm"
    temporary = output_dir / ".partial_diagnostic.webm"
    first = read_image(images[0])
    if first is None:
        raise ValueError(f"无法读取首帧：{images[0].name}")
    h, w = first.shape[:2]
    fps = float(p.get("fps") or 30) / max(1, float(p.get("video_slowdown") or 5))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("无效的视频播放帧率")
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("WebM/VP8 编码器不可用，未生成可播放总览")
    flame_frames = 0
    try:
        for index, path in enumerate(images):
            combined = job_dir / "stage2" / "combined" / (path.stem + ".png")
            flame_mask = job_dir / "stage2" / "flames" / (path.stem + ".png")
            has_flame_result = combined.is_file() and flame_mask.is_file()
            image = read_image(combined if has_flame_result else path)
            if image is None or image.shape[:2] != (h, w):
                raise ValueError(f"视频帧读取失败或尺寸不一致：{path.name}")
            frame = render_frame(image, index, path.name, masks.get(path.name, []), history, events, has_flame_result,
                                 flame_summary.get("backend") == "yolo_seg_bytetrack")
            writer.write(frame)
            flame_frames += int(has_flame_result)
            if index in (0, 20, 21):
                ok, encoded = cv2.imencode(".jpg", frame)
                if ok:
                    encoded.tofile(str(output_dir / f"frame_{index:06d}.jpg"))
    finally:
        writer.release()
    # Decode and count the finished stream before replacing a previous overview.
    cap = cv2.VideoCapture(str(temporary))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    if count != len(images):
        raise RuntimeError(f"视频验证失败：期望{len(images)}帧，解码{count}帧")
    temporary.replace(output)
    manifest = dict(path="overview/diagnostic.webm", frames=count, playback_fps=fps,
                    flame_frames=flame_frames, particle_contours=particle_path.is_file(), track_ids=particle_path.is_file(),
                    microexplosion_candidates=len(events), codec="VP8", source="model_results",
                    flame_status="available" if flame_frames == count else "partial" if flame_frames else "not_analyzed")
    manifest.update(flame_track_ids=bool(flame_summary), particle_flame_association=False if flame_summary else None,
                    sequence_contiguous=flame_summary.get("sequence_contiguous", True),
                    training_overlap=flame_summary.get("training_overlap", False),
                    source_frames=[image.name for image in images],
                    sequence_note="抽样图像展示，不是完整连续实验视频" if flame_summary.get("sequence_contiguous") is False else "按输入帧顺序展示")
    (output_dir / "video.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"总览视频：{output}（{count}帧；火焰结果{flame_frames}帧）", flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    build_overview(parser.parse_args().job)
