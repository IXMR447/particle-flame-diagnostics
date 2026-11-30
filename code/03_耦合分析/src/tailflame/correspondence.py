# -*- coding: utf-8 -*-
"""
读取上游分割项目产出的颗粒↔火焰权威对应表 correspondence.csv。

该表逐帧给出每个颗粒(particle_id)与火焰的对应关系:

    filename, particle_id, flame_id, has_flame, flame_area

语义(与「统一且跨帧稳定的 ID」一致): particle_id 是跨帧稳定的颗粒 ID,
火焰沿用其所属颗粒的 ID(即 flame_id == particle_id); has_flame == 1 表示
该颗粒在该帧拥有火焰, -1/0 表示无火焰。这里的 flame_id 列是上游按帧
临时编号的旧语义, 本工程只把它当作「是否拥有火焰」的开关来读, 统一 ID
一律以 particle_id 为准。
"""

import csv
import os


def read_correspondence(path):
    """读取 correspondence.csv, 返回 {frame: {particle_id: has_flame}}。

    逐帧、逐颗粒给出 has_flame(1=有火焰, 0=无火焰)。文件缺失时返回空字典,
    调用方应据此回退到纯掩码推导的「最近颗粒」关联。
    """
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            frame = int(r["filename"].split(".")[0])
            pid = int(r["particle_id"])
            has_flame = int(r["has_flame"])
            out.setdefault(frame, {})[pid] = has_flame
    return out
