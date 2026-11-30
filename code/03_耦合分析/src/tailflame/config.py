# -*- coding: utf-8 -*-
"""
集中配置：路径 / 阈值 / 绘图样式。

所有可调项都在这里，算法逻辑分散在其它模块。这些数值唯一决定了分析结果，
与原始单文件脚本(analyze_flame.py / make_video.py)完全一致。

路径以项目根目录(BASE_DIR)为基准，因此本项目可在任意目录下运行。
"""

import os
from pathlib import Path

# ---- 项目根目录 ----
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# ---- 分组路径 ----
GROUPS_DIR = str(BASE_DIR / "input" / "上游output")  # 每组火焰/颗粒掩码的父目录(上游分割结果的输入)
OUTPUT_ROOT = str(BASE_DIR / "output")        # 每组结果输出根目录
IMAGE_DIR = str(BASE_DIR / "input" / "raw")   # 原始图像(合成视频底图)

# ---- 当前组路径(由 set_group 切换; 初始为 None, 需先调用 set_group) ----
FLAME_DIR = None          # 火焰掩码输入目录
PARTICLE_DIR = None       # 颗粒掩码输入目录
OUTPUT_DIR = None         # 分组输出根目录
FLAME_OUT_DIR = None      # 火焰参数输出子目录
PARTICLE_OUT_DIR = None   # 颗粒参数输出子目录
COUPLING_OUT_DIR = None   # 二者参数关系(耦合)输出子目录
FEATURES_CSV = None
OUT_VIDEO = None
CORRESPONDENCE_CSV = None  # 上游分割项目产出的颗粒↔火焰权威对应表


def list_groups():
    """发现所有实验分组(如 run1/run2/run3...), 按名称排序。"""
    groups = []
    if os.path.isdir(GROUPS_DIR):
        for d in sorted(os.listdir(GROUPS_DIR)):
            if (os.path.isdir(os.path.join(GROUPS_DIR, d, "flames")) and
                    os.path.isdir(os.path.join(GROUPS_DIR, d, "particles"))):
                groups.append(d)
    return groups


def set_group(group):
    """把当前组切换到 group, 同步更新所有路径。"""
    global FLAME_DIR, PARTICLE_DIR, OUTPUT_DIR, FLAME_OUT_DIR, PARTICLE_OUT_DIR, COUPLING_OUT_DIR, FEATURES_CSV, OUT_VIDEO, CORRESPONDENCE_CSV
    FLAME_DIR = os.path.join(GROUPS_DIR, group, "flames")
    PARTICLE_DIR = os.path.join(GROUPS_DIR, group, "particles")
    OUTPUT_DIR = os.path.join(OUTPUT_ROOT, group)
    FLAME_OUT_DIR = os.path.join(OUTPUT_DIR, "flames")
    PARTICLE_OUT_DIR = os.path.join(OUTPUT_DIR, "particles")
    COUPLING_OUT_DIR = os.path.join(OUTPUT_DIR, "coupling")
    FEATURES_CSV = os.path.join(FLAME_OUT_DIR, "features.csv")
    OUT_VIDEO = os.path.join(FLAME_OUT_DIR, "flame_video.mp4")
    CORRESPONDENCE_CSV = os.path.join(GROUPS_DIR, group, "correspondence.csv")

# ---- 分析参数 ----
TRACK_DIST = 50          # 火焰时序跟踪: 前后帧质心距离小于此值视为同一火焰
MIN_AREA = 50            # 忽略小于该面积的连通域
PARTICLE_TRACK_DIST = 100  # 颗粒跨帧匹配: 前后帧质心距离小于此值视为同一颗粒

# ---- 视频参数 ----
FPS = 5                  # 慢放: 每秒5帧(每帧0.2秒)
ALPHA = 0.45             # 掩码叠加透明度
FLAME_COLOR = (0, 0, 255)      # BGR 红
PARTICLE_COLOR = (255, 0, 0)   # BGR 蓝
TIP_COLOR = (0, 255, 0)        # BGR 绿
CENTROID_COLOR = (0, 255, 255) # BGR 黄

# ---- 标定参数(需按实际标定后填写; None 表示未标定, 保持纯像素/帧输出) ----
CAPTURE_FPS = None        # 原始采集帧率(帧/秒), 用于把 px/帧 换算成 px/s
MM_PER_PX = None          # 像素标定比例(实际长度 mm / 像素), 用于把 px 换算成 mm


def is_calibrated():
    """两个标定系数都填好时返回 True, 自动启用物理单位输出(mm / mm² / mm/s)。"""
    return CAPTURE_FPS is not None and MM_PER_PX is not None

# ---- 图表配色 ----
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
CATEGORICAL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                      "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

# ---- CSV 字段顺序(与原始脚本一致) ----
FEATURE_FIELDS = ["frame", "flame_id", "area", "centroid_x", "centroid_y",
                  "tip_x", "tip_y", "length", "width", "aspect_ratio", "angle",
                  "nearest_particle", "nearest_particle_id", "nearest_dist"]
# 标定后追加的物理单位列(仅当 CAPTURE_FPS 与 MM_PER_PX 都填好时才写入)
FEATURE_FIELDS_PHYSICAL = ["area_mm2", "length_mm", "width_mm", "nearest_dist_mm"]
LIFECYCLE_FIELDS = ["flame_id", "start_frame", "end_frame", "duration",
                    "peak_frame", "peak_area", "grow_rate", "decay_rate"]

# ---- 颗粒速度 CSV 字段 ----
PARTICLE_FIELDS = ["particle_id", "frame", "x", "y", "area",
                   "vx", "vy", "speed"]
PARTICLE_FIELDS_PHYSICAL = ["vx_mm_s", "vy_mm_s", "speed_mm_s"]
PARTICLE_SUMMARY_FIELDS = ["particle_id", "first_frame", "last_frame",
                           "duration", "n_points", "mean_speed", "max_speed"]
PARTICLE_SUMMARY_FIELDS_PHYSICAL = ["mean_speed_mm_s", "max_speed_mm_s"]
