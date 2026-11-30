# -*- coding: utf-8 -*-
"""生命周期 + 尖端移动速度 + 扩张速度计算(与原始脚本逐行一致)。"""

import numpy as np


def to_arrays(rows):
    """把特征行列表转成 numpy 数组(与原始脚本的数组构造一致)。"""
    frames = np.array([r["frame"] for r in rows], dtype=int)
    fids = np.array([r["flame_id"] for r in rows], dtype=int)
    areas = np.array([r["area"] for r in rows], dtype=float)
    lengths = np.array([r["length"] for r in rows], dtype=float)
    aspects = np.array([r["aspect_ratio"] for r in rows], dtype=float)
    cx = np.array([r["centroid_x"] for r in rows], dtype=float)
    cy = np.array([r["centroid_y"] for r in rows], dtype=float)
    tx = np.array([r["tip_x"] for r in rows], dtype=float)
    ty = np.array([r["tip_y"] for r in rows], dtype=float)
    return frames, fids, areas, lengths, aspects, cx, cy, tx, ty


def compute_lifecycle(frames, fids, areas, lengths, tx, ty):
    """按火焰ID分组, 计算生命周期(出现->增长->峰值->衰减)与逐帧速度。"""
    lifecycle_rows = []
    tip_speed_all = []      # (frame, flame_id, tip_speed)
    expand_speed_all = []   # (frame, flame_id, expand_speed)

    for fid in np.unique(fids):
        m = fids == fid
        fs = frames[m]
        order = np.argsort(fs)
        fs = fs[order]
        as_ = areas[m][order]
        ls = lengths[m][order]
        txs = tx[m][order]
        tys = ty[m][order]

        start, end = fs[0], fs[-1]
        peak_idx = int(np.argmax(as_))
        peak_frame, peak_area = fs[peak_idx], as_[peak_idx]
        duration = end - start

        # 增长率 / 衰减率
        grow = (as_[peak_idx] - as_[0]) / max(1, peak_idx) if peak_idx > 0 else 0.0
        decay = (as_[-1] - as_[peak_idx]) / max(1, len(fs) - 1 - peak_idx) \
            if peak_idx < len(fs) - 1 else 0.0

        lifecycle_rows.append({
            "flame_id": int(fid), "start_frame": int(start), "end_frame": int(end),
            "duration": int(duration), "peak_frame": int(peak_frame),
            "peak_area": int(peak_area), "grow_rate": round(grow, 1),
            "decay_rate": round(decay, 1),
        })

        # 尖端移动速度 + 扩张速度(逐帧差分)
        for k in range(1, len(fs)):
            tip_speed_all.append((int(fs[k]), int(fid),
                                  float(np.hypot(txs[k] - txs[k - 1],
                                                 tys[k] - tys[k - 1]))))
            expand_speed_all.append((int(fs[k]), int(fid),
                                     float(ls[k] - ls[k - 1])))

    return lifecycle_rows, tip_speed_all, expand_speed_all
