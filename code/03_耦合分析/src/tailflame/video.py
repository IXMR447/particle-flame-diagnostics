# -*- coding: utf-8 -*-
"""把火焰分析结果合成慢放视频。与原始 make_video.py 流程一致。"""

import os
import csv

import cv2

from . import config
from .io_utils import imread_unicode, imread_gray_unicode


def video_group(group):
    """为单个实验分组合成慢放视频, 输出到 output/<group>/。"""
    config.set_group(group)
    os.makedirs(config.FLAME_OUT_DIR, exist_ok=True)
    print(f"分组 [{group}] 视频输出目录: {config.FLAME_OUT_DIR}")

    # 读取特征(尖端/质心), 按帧分组
    feat_by_frame = {}
    if os.path.isfile(config.FEATURES_CSV):
        with open(config.FEATURES_CSV, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                fr = int(r["frame"])
                feat_by_frame.setdefault(fr, []).append(r)

    images = sorted(f for f in os.listdir(config.IMAGE_DIR)
                    if f.lower().endswith((".bmp", ".png")))
    print(f"共 {len(images)} 帧待合成视频")

    writer = None
    for fname in images:
        stem = os.path.splitext(fname)[0]
        frame = int(stem)

        # 原图
        img = imread_unicode(os.path.join(config.IMAGE_DIR, fname))
        if img is None:
            print(f"  {fname} 读取失败")
            continue
        vis = img.copy()

        # 火焰叠加(红)
        fpath = os.path.join(config.FLAME_DIR, stem + ".png")
        if os.path.isfile(fpath):
            flame = imread_gray_unicode(fpath)
            if flame is not None:
                overlay = vis.copy()
                overlay[flame > 0] = config.FLAME_COLOR
                vis = cv2.addWeighted(overlay, config.ALPHA, vis, 1 - config.ALPHA, 0)

        # 颗粒叠加(蓝)
        ppath = os.path.join(config.PARTICLE_DIR, stem + ".png")
        if os.path.isfile(ppath):
            particle = imread_gray_unicode(ppath)
            if particle is not None:
                overlay = vis.copy()
                overlay[particle > 0] = config.PARTICLE_COLOR
                vis = cv2.addWeighted(overlay, config.ALPHA, vis, 1 - config.ALPHA, 0)

        # 尖端(绿) + 质心(黄)
        for r in feat_by_frame.get(frame, []):
            cx = int(round(float(r["centroid_x"])))
            cy = int(round(float(r["centroid_y"])))
            tx = int(round(float(r["tip_x"])))
            ty = int(round(float(r["tip_y"])))
            cv2.circle(vis, (cx, cy), 5, config.CENTROID_COLOR, -1)
            cv2.circle(vis, (tx, ty), 5, config.TIP_COLOR, -1)

        # 帧号文字
        cv2.putText(vis, f"frame {frame}", (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # 初始化 writer
        if writer is None:
            h, w = vis.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(config.OUT_VIDEO, fourcc, config.FPS, (w, h))
        writer.write(vis)

    if writer is not None:
        writer.release()
        print(f"视频已保存: {config.OUT_VIDEO} (FPS={config.FPS})")
    else:
        print("未生成任何帧")


def main():
    """遍历所有实验分组逐一合成视频。"""
    groups = config.list_groups()
    if not groups:
        print("未发现实验分组")
        return
    for g in groups:
        print("\n" + "=" * 60 + f"\n合成视频分组: {g}\n" + "=" * 60)
        video_group(g)


if __name__ == "__main__":
    main()
