"""Screen measured tracks for disappearance followed by local births.

These are candidates for manual review, not confirmed microexplosions.
"""
import math


def detect_candidates(rows, params=None, frame_count=None, image_size=None):
    p = params or {}
    if p.get("tracker") == "none" or p.get("micro_enabled") is False:
        return []
    gap = int(p.get("micro_window", 3))
    base_radius = float(p.get("micro_radius", 40))
    minimum = int(p.get("micro_min_children", 3))
    persistence = int(p.get("micro_min_points", 2))
    tracks = {}
    for row in rows:
        if str(row.get("interpolated", "")).lower() in ("1", "true", "1.0"):
            continue
        try:
            tid = str(row["track_id"])
            values = [float(row[k]) for k in ("frame_index", "xc_px", "yc_px", "area_px2")]
            if not tid or tid == "None" or not all(math.isfinite(v) for v in values) or values[3] <= 0:
                continue
            f, x, y, area = values
            tracks.setdefault(tid, {})[int(f)] = dict(row, frame_index=int(f), xc_px=x, yc_px=y, area_px2=area)
        except (KeyError, ValueError, TypeError):
            continue
    tracks = {tid: [points[f] for f in sorted(points)] for tid, points in tracks.items()}
    last_frame = frame_count - 1 if frame_count is not None else max(
        (t[-1]["frame_index"] for t in tracks.values()), default=-1)
    proposals = []
    for parent_id, parent in tracks.items():
        if len(parent) < persistence:
            continue
        end = parent[-1]
        f = end["frame_index"]
        if f >= last_frame:
            continue
        x, y = end["xc_px"], end["yc_px"]
        diameter = math.sqrt(4 * end["area_px2"] / math.pi)
        radius = max(base_radius, diameter * 1.5)
        if image_size and min(x, y, image_size[0] - x, image_size[1] - y) <= diameter / 2:
            continue
        if len(parent) > 1:
            prev = parent[-2]
            dt = f - prev["frame_index"]
            vx, vy = (x - prev["xc_px"]) / dt, (y - prev["yc_px"]) / dt
        else:
            vx = vy = 0
        children = []
        for child_id, child in tracks.items():
            if child_id == parent_id or len(child) < persistence:
                continue
            first = child[0]
            delay = first["frame_index"] - f
            if not 1 <= delay <= gap:
                continue
            if child[persistence - 1]["frame_index"] - first["frame_index"] > gap:
                continue
            distance = math.hypot(first["xc_px"] - (x + vx * delay), first["yc_px"] - (y + vy * delay))
            if distance > radius or first["area_px2"] >= end["area_px2"]:
                continue
            second = child[1] if len(child) > 1 else first
            later_dt = second["frame_index"] - f
            later_distance = math.hypot(second["xc_px"] - (x + vx * later_dt), second["yc_px"] - (y + vy * later_dt))
            children.append({"track_id": child_id, "birth_frame": first["frame_index"],
                             "distance_px": round(distance, 3), "area_px2": first["area_px2"],
                             "outward": later_distance > distance})
        if len(children) >= minimum:
            proposals.append({"parent_id": parent_id, "parent_frame": f,
                              "parent_filename": end.get("frame", ""),
                              "parent_x_px": x, "parent_y_px": y,
                              "parent_area_px2": end["area_px2"], "radius_px": radius, "children": children})
    used = set()
    events = []
    for event in sorted(proposals, key=lambda e: (-len(e["children"]), sum(c["distance_px"] for c in e["children"]))):
        children = [c for c in event["children"] if c["track_id"] not in used]
        if len(children) < minimum:
            continue
        used.update(c["track_id"] for c in children)
        event.update(children=children, child_count=len(children),
                     frame_index=min(c["birth_frame"] for c in children),
                     area_ratio=sum(c["area_px2"] for c in children) / event["parent_area_px2"],
                     outward_count=sum(c["outward"] for c in children),
                     status="candidate", window_frames=gap)
        events.append(event)
    return sorted(events, key=lambda e: (e["frame_index"], e["parent_id"]))
