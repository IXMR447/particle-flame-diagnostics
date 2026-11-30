# -*- coding: utf-8 -*-
"""图表生成与样式。与原始 analyze_flame.py 的绘图部分逐行一致。"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config

# 中文字体配置(Windows)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def palette(i):
    return config.CATEGORICAL_COLORS[i % len(config.CATEGORICAL_COLORS)]


def style_ax(ax, xlabel, ylabel, title):
    ax.set_facecolor(config.SURFACE)
    ax.set_xlabel(xlabel, color=config.SECONDARY, fontsize=10)
    ax.set_ylabel(ylabel, color=config.SECONDARY, fontsize=10)
    ax.set_title(title, color=config.INK, fontsize=12, loc="left", pad=12)
    ax.grid(True, color=config.GRID, linewidth=1, axis="y")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(config.AXIS)
        ax.spines[s].set_linewidth(1)
    ax.tick_params(colors=config.MUTED, labelsize=9)


def plot_area_vs_frame(frames, fids, areas):
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    fig.patch.set_facecolor(config.SURFACE)
    for fid in np.unique(fids):
        m = fids == fid
        ax.plot(frames[m], areas[m], color=palette(int(fid)), linewidth=2,
                solid_capstyle="round", solid_joinstyle="round",
                label=f"火焰{fid}")
    style_ax(ax, "Frame", "Area (px)", "火焰面积随帧变化(生命周期)")
    if len(np.unique(fids)) > 1:
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FLAME_OUT_DIR,"area_vs_frame.png"),
                facecolor=config.SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_length_vs_frame(frames, fids, lengths):
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    fig.patch.set_facecolor(config.SURFACE)
    for fid in np.unique(fids):
        m = fids == fid
        ax.plot(frames[m], lengths[m], color=palette(int(fid)), linewidth=2,
                solid_capstyle="round", solid_joinstyle="round")
    style_ax(ax, "Frame", "Length (px)", "火焰长度随帧变化")
    fig.tight_layout()
    fig.savefig(os.path.join(config.FLAME_OUT_DIR,"length_vs_frame.png"),
                facecolor=config.SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_aspect_vs_frame(frames, fids, aspects):
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    fig.patch.set_facecolor(config.SURFACE)
    for fid in np.unique(fids):
        m = fids == fid
        ax.plot(frames[m], aspects[m], color=palette(int(fid)), linewidth=2,
                solid_capstyle="round", solid_joinstyle="round")
    style_ax(ax, "Frame", "Aspect ratio", "火焰长宽比随帧变化")
    fig.tight_layout()
    fig.savefig(os.path.join(config.FLAME_OUT_DIR,"aspect_vs_frame.png"),
                facecolor=config.SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_trajectory(fids, cx, cy, tx, ty):
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    fig.patch.set_facecolor(config.SURFACE)
    for fid in np.unique(fids):
        m = fids == fid
        color = palette(int(fid))
        ax.plot(cx[m], cy[m], color=color, linewidth=2, marker="o", markersize=4,
                solid_capstyle="round", solid_joinstyle="round", label=f"火焰{fid}")
        # 尖端轨迹(虚线)
        ax.plot(tx[m], ty[m], color=color, linewidth=1.5, linestyle="--",
                marker="x", markersize=3)
    ax.invert_yaxis()
    style_ax(ax, "x (px)", "y (px)", "火焰质心(实线)与尖端(虚线)轨迹")
    if len(np.unique(fids)) > 1:
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(config.FLAME_OUT_DIR,"trajectory.png"),
                facecolor=config.SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_tip_speed(ts_frames, ts_fids, ts_vals, ylabel="Tip speed (px/frame)"):
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    fig.patch.set_facecolor(config.SURFACE)
    for fid in np.unique(ts_fids):
        m = ts_fids == fid
        ax.plot(ts_frames[m], ts_vals[m], color=palette(int(fid)), linewidth=2,
                solid_capstyle="round", solid_joinstyle="round")
    style_ax(ax, "Frame", ylabel, "火焰尖端移动速度")
    fig.tight_layout()
    fig.savefig(os.path.join(config.FLAME_OUT_DIR,"tip_speed_vs_frame.png"),
                facecolor=config.SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_expansion_speed(es_frames, es_fids, es_vals, ylabel="Expansion speed (px/frame)"):
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    fig.patch.set_facecolor(config.SURFACE)
    for fid in np.unique(es_fids):
        m = es_fids == fid
        ax.plot(es_frames[m], es_vals[m], color=palette(int(fid)), linewidth=2,
                solid_capstyle="round", solid_joinstyle="round")
    ax.axhline(0, color=config.AXIS, linewidth=1)
    style_ax(ax, "Frame", ylabel, "火焰扩张速度(长度变化率)")
    fig.tight_layout()
    fig.savefig(os.path.join(config.FLAME_OUT_DIR,"expansion_speed_vs_frame.png"),
                facecolor=config.SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_particle_trajectory(particle_dets):
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    fig.patch.set_facecolor(config.SURFACE)
    groups = {}
    for d in particle_dets:
        groups.setdefault(d["particle_id"], []).append(d)
    for pid in sorted(groups):
        grp = sorted(groups[pid], key=lambda d: d["frame"])
        xs = [d["x"] for d in grp]
        ys = [d["y"] for d in grp]
        ax.plot(xs, ys, color=palette(int(pid)), linewidth=2, marker="o",
                markersize=4, solid_capstyle="round", solid_joinstyle="round",
                label=f"颗粒{pid}")
    ax.invert_yaxis()
    style_ax(ax, "x (px)", "y (px)", "颗粒轨迹")
    if len(groups) > 1:
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(config.PARTICLE_OUT_DIR, "particle_trajectory.png"),
                facecolor=config.SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_particle_speed(vel_rows, ylabel="Particle speed (px/frame)"):
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    fig.patch.set_facecolor(config.SURFACE)
    groups = {}
    for r in vel_rows:
        groups.setdefault(r["particle_id"], []).append(r)
    for pid in sorted(groups):
        grp = sorted(groups[pid], key=lambda r: r["frame"])
        frames = [r["frame"] for r in grp if "speed" in r]
        speeds = [r["speed"] for r in grp if "speed" in r]
        if frames:
            ax.plot(frames, speeds, color=palette(int(pid)), linewidth=2,
                    solid_capstyle="round", solid_joinstyle="round",
                    label=f"颗粒{pid}")
    style_ax(ax, "Frame", ylabel, "颗粒移动速度")
    if len(groups) > 1:
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(config.PARTICLE_OUT_DIR, "particle_speed_vs_frame.png"),
                facecolor=config.SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_particles(particle_dets, vel_rows):
    """颗粒轨迹图 + 颗粒速度图(单位处理与火焰 tip/expand 速度图一致)。"""
    if not particle_dets:
        return
    plot_particle_trajectory(particle_dets)

    speed_scale = 1.0
    ylabel = "Particle speed (px/frame)"
    if config.is_calibrated():
        speed_scale = config.MM_PER_PX * config.CAPTURE_FPS
        ylabel = "Particle speed (mm/s)"

    scaled = []
    for r in vel_rows:
        rr = dict(r)
        if "speed" in rr:
            rr["speed"] = rr["speed"] * speed_scale
        scaled.append(rr)
    plot_particle_speed(scaled, ylabel)


def plot_all(frames, fids, areas, lengths, aspects, cx, cy, tx, ty,
             tip_speed_all, expand_speed_all):
    plot_area_vs_frame(frames, fids, areas)
    plot_length_vs_frame(frames, fids, lengths)
    plot_aspect_vs_frame(frames, fids, aspects)
    plot_trajectory(fids, cx, cy, tx, ty)

    # 标定后速度单位换算成 mm/s; 未标定时保持 px/帧(与原始一致)
    speed_scale = 1.0
    tip_ylabel = "Tip speed (px/frame)"
    expand_ylabel = "Expansion speed (px/frame)"
    if config.is_calibrated():
        speed_scale = config.MM_PER_PX * config.CAPTURE_FPS
        tip_ylabel = "Tip speed (mm/s)"
        expand_ylabel = "Expansion speed (mm/s)"

    # 5. 尖端移动速度
    ts_frames = np.array([t[0] for t in tip_speed_all], dtype=int)
    ts_fids = np.array([t[1] for t in tip_speed_all], dtype=int)
    ts_vals = np.array([t[2] for t in tip_speed_all], dtype=float) * speed_scale
    if len(ts_vals) > 0:
        plot_tip_speed(ts_frames, ts_fids, ts_vals, tip_ylabel)

    # 6. 扩张速度(长度变化)
    es_frames = np.array([t[0] for t in expand_speed_all], dtype=int)
    es_fids = np.array([t[1] for t in expand_speed_all], dtype=int)
    es_vals = np.array([t[2] for t in expand_speed_all], dtype=float) * speed_scale
    if len(es_vals) > 0:
        plot_expansion_speed(es_frames, es_fids, es_vals, expand_ylabel)

    print("图表已保存到:", config.FLAME_OUT_DIR)
