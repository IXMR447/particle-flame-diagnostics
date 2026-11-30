"""Keep particle identities independent across missing source frames."""
from pathlib import Path


def segment_frames(images, sparse=False):
    segments, current = [], []
    for index, image in enumerate(images):
        if index:
            previous, present = Path(images[index - 1]).stem, Path(image).stem
            gap = int(present) != int(previous) + 1 if previous.isdigit() and present.isdigit() else sparse
            if gap:
                segments.append(current)
                current = []
        current.append(index)
    if current:
        segments.append(current)
    return segments


def assign_segment_tracks(rp, detections, segments, params):
    next_id, links = 1, 0
    for indices in segments:
        indices = set(indices)
        group = [det for det in detections if det.frame_index in indices]
        if not group:
            continue
        if params.get("tracker") == "none":
            for index, det in enumerate(group, 1):
                det.track_id = index
        else:
            common = dict(max_gap=int(params["max_track_gap"]),
                          max_size_ratio=float(params["max_size_ratio"]),
                          max_color_distance=float(params["max_color_distance"]))
            rp.assign_tracks_motion(group, max_distance_px=float(params["max_track_distance"]), **common)
            links += rp.link_tracks_across_gaps(group, max_link_distance_px=float(params["max_gap_link_distance"]), **common)
        remap = {}
        for det in group:
            if det.track_id not in remap:
                remap[det.track_id] = next_id
                next_id += 1
            det.track_id = remap[det.track_id]
    return links
