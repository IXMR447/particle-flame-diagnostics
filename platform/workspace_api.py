"""Workspace actions. All evidence and review decisions remain local to a task."""
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".webm"}
LABELS = {"pending": "待进一步确认", "confirmed": "确认异常", "false_positive": "判为误报"}
REVIEW_LOCK = threading.Lock()
MERGE_LOCK = threading.Lock()
MERGES = {}


def safe_name(value, fallback="实验工作空间", limit=70):
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(value or "")).strip(" .")[:limit]
    return value or fallback


def create_workspace(workspaces_root, data_root, body, name):
    """Create an experiment-owned folder and import its immutable raw input."""
    display_name = safe_name(name)
    workspace_id = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    workspace_dir = Path(workspaces_root).resolve() / workspace_id
    input_root = Path(data_root).resolve() / ".workspace_data" / workspace_id / "input"
    workspace_dir.mkdir(parents=True, exist_ok=False)
    for stage in ("stage1", "stage2", "stage3"):
        (workspace_dir / stage).mkdir()
    try:
        imported = import_zip(input_root, body, "raw")
        dataset_dir = input_root / imported["dataset"]
        manifest = {
            "id": workspace_id,
            "name": display_name,
            "created": time.time(),
            "dataset": imported["dataset"],
            "dataset_dir": str(dataset_dir),
            "frames": imported["frames"],
        }
        (workspace_dir / "workspace.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {"ok": True, "workspace": manifest}
    except Exception:
        import shutil
        shutil.rmtree(workspace_dir, ignore_errors=True)
        shutil.rmtree(input_root.parent, ignore_errors=True)
        raise


def list_workspaces(workspaces_root):
    records = []
    root = Path(workspaces_root).resolve()
    if not root.is_dir():
        return records
    for folder in root.iterdir():
        manifest = folder / "workspace.json"
        if not folder.is_dir() or not manifest.is_file():
            continue
        try:
            record = json.loads(manifest.read_text(encoding="utf-8"))
            dataset_dir = Path(record.get("dataset_dir", ""))
            if not dataset_dir.is_dir():
                continue
            metadata = dataset_dir / "sequence_metadata.json"
            record["sequence_kind"] = (json.loads(metadata.read_text(encoding="utf-8")).get("sequence_kind")
                                       if metadata.is_file() else None)
            record["frames"] = len([p for p in dataset_dir.iterdir()
                                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
            records.append(record)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return sorted(records, key=lambda item: item.get("created", 0), reverse=True)


def get_workspace(workspaces_root, workspace_id):
    workspace_id = Path(str(workspace_id or "")).name
    manifest = child(Path(workspaces_root), workspace_id) / "workspace.json"
    if not manifest.is_file():
        raise ValueError("工作空间不存在")
    return json.loads(manifest.read_text(encoding="utf-8"))


def delete_workspace(workspaces_root, data_root, workspace_id):
    """Delete one explicitly addressed workspace; callers must check job ownership first."""
    import shutil
    record = get_workspace(workspaces_root, workspace_id)
    workspace_dir = child(Path(workspaces_root), Path(str(workspace_id)).name)
    data_container = child(Path(data_root) / ".workspace_data", Path(str(workspace_id)).name)
    shutil.rmtree(workspace_dir)
    if data_container.is_dir():
        shutil.rmtree(data_container)
    return {"ok": True, "workspace": record["id"]}


def child(root, rel):
    root = Path(root).resolve()
    target = (root / rel).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        raise ValueError("路径超出任务目录")
    return target


def import_zip(data_root, body, name):
    name = safe_name(name, "实验数据")
    if name.upper().split(".")[0] in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)), *(f"LPT{i}" for i in range(10))}:
        name = "data_" + name
    root = Path(data_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # New, unique directories only; original datasets are never overwritten.
    target = root / (name + "_" + uuid.uuid4().hex[:6])
    try:
        archive = zipfile.ZipFile(io.BytesIO(body))
    except zipfile.BadZipFile as exc:
        raise ValueError("无法读取 ZIP 文件") from exc
    with archive:
        entries = [entry for entry in archive.infolist() if not entry.is_dir()
                   and Path(entry.filename).suffix.lower() in IMAGE_EXTS
                   and "__MACOSX" not in entry.filename.split("/")]
        if not entries or len(entries) > 2000:
            raise ValueError("数据包须包含 1–2,000 帧图像")
        if sum(entry.file_size for entry in entries) > 512 * 1024 * 1024:
            raise ValueError("图像解压总量不能超过 512 MB")
        basenames = [Path(entry.filename.replace("\\", "/")).name for entry in entries]
        if len({name.casefold() for name in basenames}) != len(basenames):
            raise ValueError("不同子目录含同名图像，请整理为单个序列后导入")
        with tempfile.TemporaryDirectory(prefix=".import-", dir=str(root)) as staging:
            for entry, basename in zip(entries, basenames):
                if entry.file_size > 32 * 1024 * 1024:
                    raise ValueError("单帧图像不能超过 32 MB")
                # Extract basenames explicitly, never archive paths.
                payload = archive.read(entry)
                png = payload.startswith(b"\x89PNG\r\n\x1a\n")
                jpeg = payload.startswith(b"\xff\xd8\xff")
                bmp = payload.startswith(b"BM")
                tiff = payload.startswith((b"II*\x00", b"MM\x00*"))
                if not any((png, jpeg, bmp, tiff)):
                    raise ValueError(f"文件不是受支持的图像：{basename}")
                (Path(staging) / basename).write_bytes(payload)
            Path(staging).rename(target)
    return {"ok": True, "dataset": target.name, "frames": len(entries)}


def rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def finite_number(value, default=0):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def read_reviews(job):
    path = job.dir / "reviews.json"
    with REVIEW_LOCK:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def insights(job):
    events = []
    params = getattr(job, "params", {}) or {}
    fps = finite_number(params.get("fps"))
    def sequence_key(name):
        return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]

    track_rows = rows(job.dir / "stage1" / "result.csv")
    # Match stage one's natural filename order, including frames with no detection.
    frame_indices = {}
    for row in track_rows:
        name = row.get("filename") or row.get("frame")
        index = finite_number(row.get("frame_index"), -1)
        if name and index >= 0:
            frame_indices[name] = int(index)
    config_path = job.dir / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        dataset_dir = Path(config.get("dataset_dir", ""))
        if config.get("dataset_dir") and dataset_dir.is_dir():
            names = sorted((p.name for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=sequence_key)
            limit = int(finite_number(params.get("limit")))
            if limit > 0:
                names = names[:limit]
            frame_indices = {name: index for index, name in enumerate(names)}

    def add(kind, title, frame, summary, evidence, source, suggestion, discriminator=""):
        frame = str(frame)
        identity = hashlib.sha256(f"{kind}:{frame}:{discriminator}".encode()).hexdigest()[:16]
        preview = None
        # Prefer diagnostic overlays; masks are labelled evidence, never assumed raw images.
        stem = Path(frame).stem
        for folder in ("stage2/diagnostics", "stage2/combined", "stage2/flames", "stage1/overlay"):
            candidates = [p for p in (job.dir / folder).glob(stem + ".*") if p.suffix.lower() in IMAGE_EXTS]
            if candidates:
                preview = candidates[0].relative_to(job.dir).as_posix()
                break
        events.append(dict(id=identity, kind=kind, title=title, frame=frame, summary=summary,
                           evidence=evidence, source=source, suggestion=suggestion, preview=preview))

    from engine.microexplosion import detect_candidates
    image_size = None
    # BMP dimensions are available without loading an inference dependency.
    if config_path.is_file() and config.get("dataset_dir"):
        for name in frame_indices:
            path = Path(config["dataset_dir"]) / name
            if path.suffix.lower() == ".bmp" and path.is_file():
                import struct
                with path.open("rb") as handle:
                    header = handle.read(26)
                if len(header) >= 26 and header[:2] == b"BM":
                    w, h = struct.unpack_from("<ii", header, 18)
                    image_size = (abs(w), abs(h))
                break
    micro_events = detect_candidates(track_rows, params, max(frame_indices.values(), default=-1) + 1, image_size)
    index_names_micro = {index: name for name, index in frame_indices.items()}
    for event in micro_events:
        ids = ", ".join(c["track_id"] for c in event["children"])
        add("颗粒微爆候选", f"微爆候选：ID {event['parent_id']} → {event['child_count']} 个新颗粒",
            index_names_micro.get(event["frame_index"], str(event["frame_index"])),
            f"母颗粒最后可见后 {event['window_frames']} 帧内，预测位置 {event['radius_px']:g} px 范围内出现多个持续可见的小颗粒。",
            [f"母颗粒 ID：{event['parent_id']}；最后真实检测序号：{event['parent_frame']}",
             f"新颗粒 ID：{ids}；均小于母颗粒，排除插值点与单帧噪点。",
             f"新颗粒起始投影面积之和 / 母颗粒末次投影面积：{event['area_ratio']:.3f}（不代表质量守恒）",
             f"初步向外运动的子轨迹：{event['outward_count']}/{event['child_count']}；仅作为辅助证据。",
             "此规则只筛查母颗粒 ID 终止的情形；母 ID 延续到某个碎片时可能漏检。"],
            "stage1/result.csv · 真实轨迹起止、质心位置、投影面积",
            "回看母颗粒消失前后画面，核对碎裂与向外发散；排除遮挡、漏检、跟踪换号及分割过碎。", event["parent_id"])

    flame_frames_path = job.dir / "stage2" / "flame_frames.csv"
    supervised_flames = flame_frames_path.is_file()
    corr = rows(flame_frames_path if supervised_flames else job.dir / "stage2" / "correspondence.csv")
    flame_summary_path = job.dir / "stage2" / "flame_summary.json"
    flame_summary = json.loads(flame_summary_path.read_text(encoding="utf-8")) if flame_summary_path.is_file() else {}
    contiguous = flame_summary.get("sequence_contiguous")
    if supervised_flames and contiguous is False:
        fps = None  # Sparse samples cannot use their packed positions as experiment time.
    areas = {}
    for row in corr:
        frame = row.get("filename")
        if frame:
            areas[frame] = areas.get(frame, 0) + max(0, finite_number(row.get("flame_area")))
    ordered = sorted(areas, key=sequence_key)
    jumps = []
    for before, after in zip(ordered, ordered[1:]):
        if supervised_flames and Path(before).stem.isdigit() and Path(after).stem.isdigit() and int(Path(after).stem) != int(Path(before).stem) + 1:
            continue  # Sparse annotated samples are not adjacent experimental frames.
        if before in frame_indices and after in frame_indices and frame_indices[after] - frame_indices[before] != 1:
            continue  # Missing table rows must not masquerade as adjacent-frame jumps.
        a, b = areas[before], areas[after]
        ratio = abs(b - a) / max(a, 1)
        if ratio >= 0.5:
            jumps.append((ratio, before, after, a, b))
    for ratio, before, after, a, b in sorted(jumps, reverse=True)[:12]:
        add("火焰面积变化", "火焰面积显著增加" if b > a else "火焰面积显著减小", after,
            f"{before} → {after}，面积变化 {ratio:.0%}，建议核对原图。",
            [f"前帧{'火焰联合掩膜面积' if supervised_flames else '粒火对应面积之和'}：{a:g} px²", f"当前帧{'火焰联合掩膜面积' if supervised_flames else '粒火对应面积之和'}：{b:g} px²",
             f"变化比值 |当前−前帧| / max(前帧,1)：{ratio:.3f}；筛查阈值 0.5",
             "统计来自监督分割的联合掩膜，F ID未与颗粒关联。" if supervised_flames else "统计来自对应表，不等同于全图联合掩膜面积。零面积转非零可能是正常点火。"],
            "stage2/flame_frames.csv · 联合掩膜面积" if supervised_flames else "stage2/correspondence.csv · filename, flame_area",
            "检查前后两帧是否出现真实点火、火焰离开视野或分割误检；稳定性不能代替正确性。")

    particle_sequence = job.dir / "stage1" / "sequence_summary.json"
    particle_contiguous = (json.loads(particle_sequence.read_text(encoding="utf-8")).get("sequence_contiguous", True)
                           if particle_sequence.is_file() else True)
    if not particle_contiguous:
        fps = None
    tracks = {}
    for row in track_rows:
        tid = row.get("track_id")
        if tid and str(row.get("interpolated", "")).lower() not in ("true", "1"):
            tracks.setdefault(tid, []).append(row)
    earliest = min(frame_indices.values(), default=0)
    for tid, track in (sorted(tracks.items())[:50] if particle_contiguous else []):
        first = min(track, key=lambda r: finite_number(r.get("frame_index"), float("inf")))
        start = finite_number(first.get("frame_index"), float("inf"))
        if start <= earliest or not math.isfinite(start):
            continue
        frame = first.get("filename") or first.get("frame") or str(int(start))
        add("颗粒出现线索", f"颗粒 ID {tid} 首次出现", frame,
            "序列中途出现新的真实检测轨迹，可能与脱落、遮挡结束或漏检有关。",
            [f"轨迹 ID：{tid}；起始帧序号：{int(start)}", f"真实检测点：{len(track)} 个",
             f"轨迹质量字段：{first.get('track_quality') or '未提供'}", "轨迹起点只是候选线索，没有验证母体分离距离或物理脱落事件。"],
            "stage1/result.csv · track_id, frame_index, interpolated",
            "对照母体轮廓和前后帧，确认是否真实脱离；排除遮挡、重编号和漏检。", tid)
        if len(events) >= 30:
            break

    last_index = max(frame_indices.values(), default=-1)
    for tid, track in (sorted(tracks.items())[:50] if particle_contiguous else []):
        track = sorted(track, key=lambda row: finite_number(row.get("frame_index"), -1))
        if len(track) < 2:
            continue
        last = track[-1]
        end = finite_number(last.get("frame_index"), -1)
        if 0 <= end < last_index:
            add("颗粒消失线索", f"颗粒 ID {tid} 最后可见", last.get("filename") or last.get("frame") or str(int(end)),
                "轨迹在已观测序列结束前终止，请回看末次检测后的画面。",
                [f"轨迹 ID：{tid}；末次真实检测序号：{int(end)}", "轨迹终止可能来自出视野、遮挡、漏检或重编号，不能据此认定燃尽。"],
                "stage1/result.csv · track_id, frame_index, interpolated", "核对前后帧，区分消失、遮挡与跟踪中断。", tid)
        for previous, current in zip(track, track[1:]):
            # Adjacent real detections only; do not call a gap an instantaneous jump.
            if finite_number(current.get("frame_index"), -1) - finite_number(previous.get("frame_index"), -1) != 1:
                continue
            a = finite_number(previous.get("speed_px_s"), -1)
            b = finite_number(current.get("speed_px_s"), -1)
            if a <= 0 or b < 0 or abs(b - a) / a < 0.5:
                continue
            add("颗粒速度变化", f"颗粒 ID {tid} 速度显著变化", current.get("filename") or current.get("frame") or str(current["frame_index"]),
                f"相邻真实检测速度由 {a:g} 变为 {b:g} px/s，变化 {abs(b-a)/a:.0%}。",
                [f"轨迹 ID：{tid}；原始坐标差分速度（未使用拟合速度）", "相对变化阈值 50%；低速噪声、错配和定位抖动也可能触发。"],
                "stage1/result.csv · speed_px_s, frame_index", "核对轨迹身份和位置变化；该线索不解释受力或燃烧机理。", tid)
            break  # One representative speed change per track keeps review manageable.

    index_names = {index: name for name, index in frame_indices.items()}
    preview_by_stem = {}
    for folder in ("stage2/diagnostics", "stage2/combined", "stage2/flames", "stage1/overlay"):
        for path in sorted((job.dir / folder).glob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                preview_by_stem.setdefault(path.stem, path.relative_to(job.dir).as_posix())
    for event in events:
        index = frame_indices.get(event["frame"])
        event["frame_index"] = index
        event["time_ms"] = round(index * 1000 / fps, 3) if index is not None and fps > 0 else None
        event["window"] = []
        if index is not None:
            start, end = max(0, index - 3), min(last_index, index + 3)
            event["window_label"] = f"序号 {start}–{end}（关键帧前后各 3 帧，边界截断）"
            for i in range(start, end + 1):
                name = index_names.get(i)
                if not name:
                    continue
                preview = preview_by_stem.get(Path(name).stem)
                event["window"].append({"frame": name, "index": i, "preview": preview, "key": i == index})
        else:
            event["window_label"] = "缺少可靠帧序号，暂不换算时间"

    particles = [e for e in events if e["kind"].startswith("颗粒") and e["frame_index"] is not None]
    flames = [e for e in events if e["kind"] == "火焰面积变化" and e["frame_index"] is not None]
    matches = []
    for particle in particles:
        nearby = [f for f in flames if abs(f["frame_index"] - particle["frame_index"]) <= 3]
        if nearby:
            flame = min(nearby, key=lambda f: abs(f["frame_index"] - particle["frame_index"]))
            delta = flame["frame_index"] - particle["frame_index"]
            matches.append({"particle_id": particle["id"], "flame_id": flame["id"],
                            "particle": particle["title"], "flame": flame["title"],
                            "delta_frames": delta, "delta_ms": round(delta * 1000 / fps, 3) if fps > 0 else None})

    reviews = {record["event_id"]: record["label"] for record in read_reviews(job)}
    for event in events:
        event["review_status"] = reviews.get(event["id"], "待核验")
    message = "已根据本地结果筛查候选，需人工核验。" if events else (
        "已读取分析结果，未命中当前候选筛查规则。" if track_rows or corr else "尚无可分析的轨迹或火焰逐帧记录。")
    if supervised_flames:
        message += " 火焰 F ID 独立于颗粒 ID，未建立粒火对应；火焰面积变化不能单独证明颗粒微爆。"
    analysis = {"particle_available": (job.dir / "stage1" / "result.csv").is_file(),
                "flame_available": bool(corr), "flame_frames": len({r.get("filename") for r in corr if r.get("filename")}),
                "sequence_contiguous": contiguous, "training_overlap": flame_summary.get("training_overlap", False),
                "particle_association": flame_summary.get("particle_association") if supervised_flames else None}
    return {"ok": True, "mode": "rules", "events": events, "matches": matches, "fps": fps or None, "analysis": analysis,
            "message": message}


def save_review(job, payload):
    event = next((e for e in insights(job)["events"] if e["id"] == payload.get("event_id")), None)
    if event is None:
        raise ValueError("事件不存在或任务产物已变化，请重新筛查")
    decision = payload.get("decision")
    note = str(payload.get("note") or "").strip()
    if decision not in LABELS or not note or len(note) > 2000:
        raise ValueError("请选择核验判断，并填写 1–2,000 字纠错意见")
    record = {"id": uuid.uuid4().hex, "created": time.time(), "event_id": event["id"],
              "title": event["title"], "frame": event["frame"], "source": event["source"],
              "decision": decision, "label": LABELS[decision], "note": note}
    path = job.dir / "reviews.json"
    with REVIEW_LOCK:
        records = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
        records.append(record)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)
    return {"ok": True, "review": record}


def list_media(job):
    manifest_path = job.dir / "overview" / "video.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    files = []
    for path in sorted(job.dir.rglob("*"), key=lambda p: [int(v) if v.isdigit() else v.lower() for v in re.split(r"(\d+)", p.as_posix())]):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS or path.name.startswith(".partial_"):
            continue
        rel = path.relative_to(job.dir).as_posix()
        category = "overview" if rel.startswith("overview/") else "merged" if rel.startswith("merged/") else "tracks" if "tracks_videos/" in rel else "legacy"
        title = "逐帧分析总览" if category == "overview" else "手动拼接结果" if category == "merged" else path.stem
        files.append(dict(path=rel, size=path.stat().st_size, category=category, title=title,
                          browser_playable=path.suffix.lower() == ".webm"))
    return {"ok": True, "files": files, "overview": manifest}


def start_merge(job, payload, python_exe, base):
    paths = payload.get("paths")
    fps = payload.get("fps", 30)
    if not isinstance(paths, list) or not 2 <= len(paths) <= 8 or len(set(paths)) != len(paths):
        raise ValueError("请选择 2–8 段不同的视频")
    if fps not in (15, 30, 60):
        raise ValueError("输出帧率仅支持 15 / 30 / 60")
    resolved = [child(job.dir, str(rel)) for rel in paths]
    if any(not p.is_file() or p.suffix.lower() not in VIDEO_EXTS for p in resolved):
        raise ValueError("所选视频不存在或格式不受支持")
    # Video composition is independent of the GPU/model environment.
    if not Path(python_exe).is_file():
        python_exe = sys.executable
    with MERGE_LOCK:
        if any(v["job"] == job.id and v["status"] == "running" for v in MERGES.values()):
            raise ValueError("此任务已有视频正在合并")
        merge_id = uuid.uuid4().hex[:16]
        output_dir = job.dir / "merged"
        output_dir.mkdir(exist_ok=True)
        path = output_dir / f"merged_{merge_id}.webm"
        config = output_dir / f"merge_{merge_id}.json"
        config.write_text(json.dumps({"paths": [str(p) for p in resolved], "output": str(path), "fps": fps}), encoding="utf-8")
        MERGES[merge_id] = {"job": job.id, "status": "running", "message": "视频合并中…"}

    def worker():
        try:
            proc = subprocess.run([python_exe, str(base / "engine" / "merge_video.py"), str(config)],
                                  capture_output=True, timeout=600, text=True, encoding="utf-8", errors="replace")
            if proc.returncode or not path.is_file():
                raise ValueError((proc.stderr or proc.stdout or "合并失败")[-400:])
            result = {"job": job.id, "status": "done", "message": "合并完成，可播放或在任务产物中下载。", "path": path.relative_to(job.dir).as_posix()}
        except Exception as exc:
            result = {"job": job.id, "status": "failed", "message": str(exc)}
        with MERGE_LOCK:
            MERGES[merge_id] = result
    threading.Thread(target=worker, daemon=True).start()
    return {"ok": True, "merge_id": merge_id}


def merge_status(job, merge_id):
    with MERGE_LOCK:
        record = MERGES.get(merge_id)
        if record is None or record["job"] != job.id:
            raise ValueError("合并任务不存在，服务重启后请查看任务的 merged 目录")
        return {"ok": True, **record}
