# -*- coding: utf-8 -*-
"""
颗粒速度计算(基于 features.py 采集的颗粒轨迹)。

速度公式参考「颗粒追踪」工程(铝液滴 YOLO-seg 连续帧分析)的速度计算:

    Δt = frame_gap / fps
    vx = Δx / Δt ,  vy = Δy / Δt ,  speed = √(vx² + vy²)

本工程沿用自身约定: 内部速度以「像素/帧」存放(vx = Δx / frame_gap), 与
tip_speed / expand_speed 一致; 标定后(见 config.is_calibrated)追加 mm/s:

    speed_mm_s = speed(px/帧) × CAPTURE_FPS × MM_PER_PX
               = Δx / (frame_gap / fps) × MM_PER_PX   ← 与参考工程等价
"""

import math

import numpy as np

from . import config


def compute_velocities(particle_dets):
    """按 particle_id 分组, 对相邻帧差分计算逐帧速度。

    每条轨迹首帧没有上一帧, 速度字段留空(不写入键, CSV 中为空); 其余帧
    vx/vy/speed 为 px/帧, 标定后追加 vx_mm_s/vy_mm_s/speed_mm_s。
    """
    groups = {}
    for d in particle_dets:
        groups.setdefault(d["particle_id"], []).append(d)

    fps = config.CAPTURE_FPS
    k = config.MM_PER_PX
    calibrated = config.is_calibrated()

    rows = []
    for pid in sorted(groups):
        grp = sorted(groups[pid], key=lambda d: d["frame"])
        prev = None
        for cur in grp:
            row = {
                "particle_id": int(pid),
                "frame": int(cur["frame"]),
                "x": round(cur["x"], 2),
                "y": round(cur["y"], 2),
                "area": int(cur["area"]),
            }
            if prev is not None:
                gap = cur["frame"] - prev["frame"]
                if gap > 0:
                    vx = (cur["x"] - prev["x"]) / gap
                    vy = (cur["y"] - prev["y"]) / gap
                    speed = math.hypot(vx, vy)
                    row["vx"] = round(vx, 3)
                    row["vy"] = round(vy, 3)
                    row["speed"] = round(speed, 3)
                    if calibrated:
                        row["vx_mm_s"] = round(vx * fps * k, 3)
                        row["vy_mm_s"] = round(vy * fps * k, 3)
                        row["speed_mm_s"] = round(speed * fps * k, 3)
            rows.append(row)
            prev = cur

    return rows


def build_summary(particle_dets):
    """颗粒轨迹级汇总(与 lifecycle.csv 的火炬级汇总对应)。"""
    groups = {}
    for d in particle_dets:
        groups.setdefault(d["particle_id"], []).append(d)

    fps = config.CAPTURE_FPS
    k = config.MM_PER_PX
    calibrated = config.is_calibrated()

    summary = []
    for pid in sorted(groups):
        grp = sorted(groups[pid], key=lambda d: d["frame"])
        speeds = []
        for prev, cur in zip(grp[:-1], grp[1:]):
            gap = cur["frame"] - prev["frame"]
            if gap <= 0:
                continue
            speeds.append(math.hypot(cur["x"] - prev["x"],
                                     cur["y"] - prev["y"]) / gap)

        row = {
            "particle_id": int(pid),
            "first_frame": int(grp[0]["frame"]),
            "last_frame": int(grp[-1]["frame"]),
            "duration": int(grp[-1]["frame"] - grp[0]["frame"]),
            "n_points": len(grp),
        }
        if speeds:
            row["mean_speed"] = round(float(np.mean(speeds)), 3)
            row["max_speed"] = round(float(np.max(speeds)), 3)
            if calibrated:
                row["mean_speed_mm_s"] = round(float(np.mean(speeds)) * fps * k, 3)
                row["max_speed_mm_s"] = round(float(np.max(speeds)) * fps * k, 3)
        summary.append(row)

    return summary
