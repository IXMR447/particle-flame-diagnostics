# -*- coding: utf-8 -*-
"""
颗粒-火焰耦合分析(对应文档 6.1 ~ 6.7)。

读取主流水线产出的 features.csv / particles.csv / lifecycle.csv, 按帧合并
颗粒与火焰数据, 完成空间位置耦合、尺度关系、动态过程、统计关联与燃烧状态
初步表征, 输出统一保存至 output/<组名>/coupling/。

仅依赖 numpy + matplotlib + 标准库(与主流水线一致, 不依赖 pandas/scipy)。
Pearson 相关系数用 np.corrcoef, 互相关时滞用 np.correlate 实现。

字段映射(本文档实际 CSV -> 耦合表字段):
    particles.csv: x->p_cx, y->p_cy, speed->p_speed, sqrt(area/pi)->p_radius
    features.csv : centroid_x->f_cx, centroid_y->f_cy, area->f_area,
                   length->f_length, aspect_ratio->f_aspect, angle->f_angle
    tip_speed / expansion_speed 由 features.csv 火焰轨迹逐帧差分计算。

运行:  python src/coupling/analyze_coupling.py
"""

import csv
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 路径 ----
BASE_DIR = Path(__file__).resolve().parent.parent.parent
INPUT_DIR = BASE_DIR / "output"                # 结果根目录(每个分组一个子目录)
OUT_DIR = BASE_DIR / "output" / "coupling"     # 默认输出; run_group 会按分组覆盖

# ---- 绘图样式(与 tailflame/config.py 一致) ----
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
CATEGORICAL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                      "#e87ba4", "#008300", "#4a3aa7", "#e34948"]


# ============================================================ 工具函数

def _num(s):
    """把字符串尽量转成 int / float, 空串返回 None。"""
    s = (s or "").strip()
    if s == "":
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def read_csv(path):
    """读 CSV 为 list[dict], 数值列自动转换。"""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in list(r.keys()):
            r[k] = _num(r[k])
    return rows


def write_csv(path, rows, fields):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    print(f"已保存: {path}")


def list_groups():
    """发现 output/ 下含 features.csv 与 particles.csv 的结果分组。"""
    groups = []
    if INPUT_DIR.is_dir():
        for d in sorted(os.listdir(INPUT_DIR)):
            p = INPUT_DIR / d
            if p.is_dir() and (p / "flames" / "features.csv").exists() and (p / "particles" / "particles.csv").exists():
                groups.append(d)
    return groups


def load_data(group):
    """读取指定分组的 features / particles / lifecycle。"""
    feats = read_csv(INPUT_DIR / group / "flames" / "features.csv")
    parts = read_csv(INPUT_DIR / group / "particles" / "particles.csv")
    life = read_csv(INPUT_DIR / group / "flames" / "lifecycle.csv")
    return feats, parts, life


def pearson(a, b):
    """Pearson 相关系数; 样本不足或零方差返回 None。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return None
    a, b = a[m], b[m]
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def cross_corr_lag(a, b):
    """互相关时滞(帧)。正值表示 a 超前 b(与文档示例一致)。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    cc = np.correlate(a - a.mean(), b - b.mean(), mode="full")
    return int(cc.argmax()) - (n - 1)


def per_frame_count(rows, key):
    """每帧的 key 去重计数。"""
    d = defaultdict(set)
    for r in rows:
        d[r["frame"]].add(r[key])
    return {f: len(v) for f, v in d.items()}


def per_frame_sum(rows, key):
    """每帧的 key 求和。"""
    d = defaultdict(float)
    for r in rows:
        if r.get(key) is not None:
            d[r["frame"]] += r[key]
    return dict(d)


def per_frame_mean(rows, key):
    """每帧的 key 均值。"""
    d = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            d[r["frame"]].append(r[key])
    return {f: float(np.mean(v)) for f, v in d.items()}


def style_ax(ax, xlabel, ylabel, title):
    ax.set_facecolor(SURFACE)
    ax.set_xlabel(xlabel, color=SECONDARY, fontsize=10)
    ax.set_ylabel(ylabel, color=SECONDARY, fontsize=10)
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=12)
    ax.grid(True, color=GRID, linewidth=1, axis="y")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(1)
    ax.tick_params(colors=MUTED, labelsize=9)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存: {OUT_DIR / name}")


# ============================================================ 6.1 数据整合与时空对齐

def _per_flame_speeds(feats):
    """对每条火焰轨迹逐帧差分, 得到 tip_speed 与 expansion_speed。

    返回 {(flame_id, frame): (tip_speed, expansion_speed)}, 单位 px/帧。
    """
    by = defaultdict(list)
    for r in feats:
        by[r["flame_id"]].append(r)
    out = {}
    for fid, grp in by.items():
        grp.sort(key=lambda r: r["frame"])
        for prev, cur in zip(grp[:-1], grp[1:]):
            gap = cur["frame"] - prev["frame"]
            if gap <= 0:
                continue
            tip = math.hypot(cur["tip_x"] - prev["tip_x"],
                             cur["tip_y"] - prev["tip_y"]) / gap
            exp = (cur["length"] - prev["length"]) / gap
            out[(fid, cur["frame"])] = (tip, exp)
    return out


def align_frames(feats, parts):
    """按帧合并颗粒与火焰 -> coupled_features.csv, 返回耦合行列表。

    particle_id 与 flame_id 是统一且跨帧稳定的 ID(flame_id == particle_id),
    火焰直接沿用其所属颗粒的 particle_id, 因此按统一 ID(flame_id)关联即可,
    无需重复计算最近邻。
    """
    speed_map = _per_flame_speeds(feats)
    pindex = {(r["particle_id"], r["frame"]): r for r in parts}

    rows = []
    for f in feats:
        pid = f.get("flame_id")          # 统一 ID == particle_id
        if pid is None or pid < 0:
            continue
        p = pindex.get((pid, f["frame"]))
        tip, exp = speed_map.get((f["flame_id"], f["frame"]), (None, None))
        rows.append({
            "frame": f["frame"],
            "particle_id": pid,
            "p_cx": round(p["x"], 2) if p else None,
            "p_cy": round(p["y"], 2) if p else None,
            "p_speed": round(p["speed"], 3) if p and p.get("speed") is not None else None,
            "p_radius": round(math.sqrt(p["area"] / math.pi), 2) if p else None,
            "flame_id": f["flame_id"],
            "f_cx": round(f["centroid_x"], 2),
            "f_cy": round(f["centroid_y"], 2),
            "f_area": f["area"],
            "f_length": f["length"],
            "f_aspect": f["aspect_ratio"],
            "f_angle": f["angle"],
            "nearest_dist": f["nearest_dist"],
            "tip_speed": round(tip, 3) if tip is not None else None,
            "expansion_speed": round(exp, 3) if exp is not None else None,
        })

    fields = ["frame", "particle_id", "p_cx", "p_cy", "p_speed", "p_radius",
              "flame_id", "f_cx", "f_cy", "f_area", "f_length", "f_aspect",
              "f_angle", "nearest_dist", "tip_speed", "expansion_speed"]
    write_csv(OUT_DIR / "coupled_features.csv", rows, fields)
    return rows


# ============================================================ 6.2 空间位置耦合分析

def spatial_analysis(feats, parts):
    dists = [r["nearest_dist"] for r in feats if r.get("nearest_dist") is not None]
    dists = np.asarray(dists, dtype=float)
    near_ratio = float((dists < 10).mean() * 100)

    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.hist(dists, bins=50, edgecolor="black", color=CATEGORICAL_COLORS[0], alpha=0.85)
    ax.axvline(10, color=CATEGORICAL_COLORS[1], ls="--", lw=1)
    style_ax(ax, "nearest_dist (px)", "帧-火焰实例数",
             f"颗粒-火焰最近距离分布 (中位 {np.median(dists):.1f}px, <10px 占 {near_ratio:.1f}%)")
    _save(fig, "dist_hist.png")

    # 6.2.2 帧内颗粒密度 vs 火焰覆盖面积
    n_particles = per_frame_count(parts, "particle_id")
    total_flame_area = per_frame_sum(feats, "area")
    frames = sorted(set(n_particles) | set(total_flame_area))
    pv = np.array([n_particles.get(f, 0) for f in frames], dtype=float)
    fv = np.array([total_flame_area.get(f, 0) for f in frames], dtype=float)
    r = pearson(pv, fv)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax = axes[0]
    ax.scatter(pv, fv, s=18, color=CATEGORICAL_COLORS[0], alpha=0.7, edgecolor="white")
    style_ax(ax, "n_particles", "total_flame_area (px²)",
             f"颗粒密度 vs 火焰面积 (r={r:.2f})" if r is not None else "颗粒密度 vs 火焰面积")
    ax = axes[1]
    ax.plot(frames, pv / max(1, pv.max()), color=CATEGORICAL_COLORS[1], lw=2, label="颗粒数(归一)")
    ax.plot(frames, fv / max(1, fv.max()), color=CATEGORICAL_COLORS[2], lw=2, label="火焰面积(归一)")
    ax.legend(fontsize=8, frameon=False)
    style_ax(ax, "Frame", "归一化值", "颗粒密度与火焰面积时序")
    _save(fig, "density_vs_area.png")

    print(f"[6.2.1] nearest_dist 中位 {np.median(dists):.1f}px / 均值 {dists.mean():.1f}px, "
          f"<10px 占 {near_ratio:.1f}%")
    print(f"[6.2.2] n_particles vs total_flame_area 相关系数 r = {r if r is None else round(r, 3)}")
    return dists


# ============================================================ 6.3 尺度关系分析

def scale_analysis(coupled):
    valid = [r for r in coupled
             if r.get("p_radius") is not None and r.get("f_aspect") is not None
             and r["p_radius"] > 0]
    if len(valid) < 3:
        print("[6.3] 有效(颗粒,火焰)对不足, 跳过尺度分析")
        return

    # 6.3.2 粒径分档 vs 火焰长宽比箱线图
    radii = [r["p_radius"] for r in valid]
    q1, q2 = np.quantile(radii, [1 / 3, 2 / 3])
    def bucket(rd):
        if rd <= q1:
            return "小"
        if rd <= q2:
            return "中"
        return "大"
    groups = {"小": [], "中": [], "大": []}
    for r in valid:
        groups[bucket(r["p_radius"])].append(r["f_aspect"])
    labels = ["小", "中", "大"]
    data = [groups[g] for g in labels]

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    bp = ax.boxplot(data, labels=labels, patch_artist=True, widths=0.5)
    for patch, c in zip(bp["boxes"], CATEGORICAL_COLORS[:3]):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    style_ax(ax, "颗粒半径分档(小/中/大)", "f_aspect", "颗粒尺寸与火焰长宽比")
    _save(fig, "aspect_boxplot.png")

    print(f"[6.3.2] 半径分档阈值 {q1:.1f}/{q2:.1f}px; "
          f"各档长宽比中位: 小={np.median(data[0]):.2f} 中={np.median(data[1]):.2f} 大={np.median(data[2]):.2f}")


# ============================================================ 6.4 动态过程耦合分析

def dynamic_analysis(coupled, parts, feats, life):
    # 6.4.1 颗粒速度均值 vs 火焰扩张速度均值
    pv = defaultdict(list)
    for r in parts:
        if r.get("speed") is not None:
            pv[r["frame"]].append(r["speed"])
    speed_map = _per_flame_speeds(feats)
    ev = defaultdict(list)
    for (fid, frame), (tip, exp) in speed_map.items():
        ev[frame].append(exp)

    frames = sorted(set(pv) & set(ev))
    p_series = np.array([np.mean(pv[f]) for f in frames])
    e_series = np.array([np.mean(ev[f]) for f in frames])
    r = pearson(p_series, e_series)
    lag = cross_corr_lag(p_series, e_series)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax = axes[0]
    ax.plot(frames, p_series, color=CATEGORICAL_COLORS[1], lw=2, label="颗粒速度均值")
    ax.plot(frames, e_series, color=CATEGORICAL_COLORS[2], lw=2, label="火焰扩张速度均值")
    ax.legend(fontsize=8, frameon=False)
    style_ax(ax, "Frame", "px/帧", f"速度时序 (r={r if r is None else round(r, 3)}, 时滞 {lag} 帧)")
    ax = axes[1]
    ax.scatter(p_series, e_series, s=18, color=CATEGORICAL_COLORS[0], alpha=0.7, edgecolor="white")
    style_ax(ax, "颗粒速度均值 (px/帧)", "火焰扩张速度均值 (px/帧)",
             f"相关性散点 (r={r if r is None else round(r, 3)})")
    _save(fig, "speed_correlation.png")
    print(f"[6.4.1] 颗粒速度 vs 火焰扩张速度: r = {r if r is None else round(r, 3)}, "
          f"互相关时滞 = {lag} 帧(正值=颗粒超前)")

    # 6.4.2 运动方向一致性
    pang = {}
    for r in parts:
        if r.get("vx") is not None and r.get("vy") is not None:
            pang[(r["particle_id"], r["frame"])] = math.degrees(math.atan2(r["vy"], r["vx"]))
    fang = {(r["flame_id"], r["frame"]): r["angle"] for r in feats if r.get("angle") is not None}

    diffs = []
    for r in coupled:
        ap = pang.get((r["particle_id"], r["frame"]))
        af = fang.get((r["flame_id"], r["frame"]))
        if ap is None or af is None:
            continue
        d = (ap - af) % 180          # 火焰取向模 180°, 方向差折到 [-90, 90]
        if d > 90:
            d -= 180
        diffs.append(d)
    diffs = np.asarray(diffs, dtype=float)
    within15 = float((np.abs(diffs) <= 15).mean() * 100) if len(diffs) else float("nan")

    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    if len(diffs):
        ax.hist(diffs, bins=36, edgecolor="black", color=CATEGORICAL_COLORS[3], alpha=0.85)
        ax.axvline(-15, color=CATEGORICAL_COLORS[1], ls="--", lw=1)
        ax.axvline(15, color=CATEGORICAL_COLORS[1], ls="--", lw=1)
    style_ax(ax, "Δθ (°)", "关联对数", f"颗粒运动方向 vs 火焰取向方向差 (|Δθ|≤15° 占 {within15:.1f}%)")
    _save(fig, "direction_diff.png")
    print(f"[6.4.2] 方向差 |角度差|<=15度 占比 {within15:.1f}%")

    # 6.4.3 时序对应(火焰出现 vs 所属颗粒首次出现)
    # 统一 ID 下 flame_id == nearest_particle_id == 所属颗粒的 particle_id,
    # 故这里每个火焰的「所属颗粒」即它自身, 计算点火滞后 = 火焰起帧 - 颗粒首现帧。
    flame_particles = defaultdict(set)
    for r in feats:
        if r.get("nearest_particle_id") is not None and r["nearest_particle_id"] >= 0:
            flame_particles[r["flame_id"]].add(r["nearest_particle_id"])
    particle_first = {}
    for r in parts:
        pid = r["particle_id"]
        if pid not in particle_first or r["frame"] < particle_first[pid]:
            particle_first[pid] = r["frame"]

    timing_rows = []
    for lc in life:
        fid = lc["flame_id"]
        firsts = [particle_first[p] for p in flame_particles.get(fid, set()) if p in particle_first]
        arrival = min(firsts) if firsts else None
        timing_rows.append({
            "flame_id": fid,
            "start_frame": lc["start_frame"],
            "peak_frame": lc["peak_frame"],
            "end_frame": lc["end_frame"],
            "nearby_particle_first_frame": arrival,
            "ignition_lag": (lc["start_frame"] - arrival) if arrival is not None else None,
        })
    write_csv(OUT_DIR / "timing_summary.csv", timing_rows,
              ["flame_id", "start_frame", "peak_frame", "end_frame",
               "nearby_particle_first_frame", "ignition_lag"])


# ============================================================ 6.5 统计特征关联分析

def statistical_analysis(parts, feats):
    # 6.5.1 帧级颗粒数 vs 活跃火焰数
    n_particles = per_frame_count(parts, "particle_id")
    n_flames = per_frame_count(feats, "flame_id")
    frames = sorted(set(n_particles) | set(n_flames))
    pv = np.array([n_particles.get(f, 0) for f in frames], dtype=float)
    nf = np.array([n_flames.get(f, 0) for f in frames], dtype=float)
    r = pearson(pv, nf)
    lag = cross_corr_lag(pv, nf)

    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.plot(frames, pv, color=CATEGORICAL_COLORS[1], lw=2, label="颗粒数 n_particles")
    ax.plot(frames, nf, color=CATEGORICAL_COLORS[2], lw=2, label="活跃火焰数 n_flames")
    ax.legend(fontsize=8, frameon=False)
    style_ax(ax, "Frame", "数量", f"颗粒数与火焰数时序共变 (r={r if r is None else round(r, 3)}, 时滞 {lag} 帧)")
    _save(fig, "timeseries.png")
    print(f"[6.5.1] n_particles vs n_flames: r = {r if r is None else round(r, 3)}, "
          f"时滞 = {lag} 帧(正值=颗粒超前)")

    # 6.5.2 面积比 R(t) = Σ颗粒面积 / Σ火焰面积
    pa = per_frame_sum(parts, "area")
    fa = per_frame_sum(feats, "area")
    frames = sorted(set(pa) | set(fa))
    R = [pa.get(f, 0) / fa.get(f, 0) if fa.get(f, 0) > 0 else None for f in frames]

    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.plot(frames, R, color=CATEGORICAL_COLORS[0], lw=2)
    style_ax(ax, "Frame", "R(t) = Σ颗粒面积 / Σ火焰面积", "两相面积比时序变化")
    _save(fig, "area_ratio.png")
    print("[6.5.2] 面积比 R(t) 已绘制")


# ============================================================ 6.6 燃烧状态初步表征

def characterize_state(parts, feats):
    n_particles = per_frame_count(parts, "particle_id")
    n_flames = per_frame_count(feats, "flame_id")
    total_flame_area = per_frame_sum(feats, "area")
    mean_nd = per_frame_mean(feats, "nearest_dist")

    frames = sorted(set(n_particles) | set(n_flames) | set(total_flame_area))
    pv = np.array([n_particles.get(f, 0) for f in frames], dtype=float)
    fv = np.array([total_flame_area.get(f, 0) for f in frames], dtype=float)

    # 阈值: 颗粒数中位、火焰面积(>0 时)中位 —— 文档注明阈值须按每组数据独立确定
    p_med = float(np.median(pv))
    f_med = float(np.median(fv[fv > 0])) if (fv > 0).any() else 0.0

    nd_vals = np.array([mean_nd.get(f, np.nan) for f in frames], dtype=float)
    q1, q3 = np.nanpercentile(nd_vals, 25), np.nanpercentile(nd_vals, 75)
    nd_hi = q3 + 1.5 * (q3 - q1)

    rows = []
    for i, f in enumerate(frames):
        p, a, nfl = pv[i], fv[i], n_flames.get(f, 0)
        if nfl == 0:
            state = "无火焰"
        elif p >= p_med and a < f_med:
            state = "颗粒主导期"
        elif p >= p_med and a >= f_med:
            state = "充分燃烧期"
        elif p < p_med and a >= f_med:
            state = "气相余燃期"
        else:
            state = "衰退熄灭期"
        nd = nd_vals[i]
        rows.append({
            "frame": f,
            "n_particles": int(p),
            "n_flames": int(nfl),
            "total_flame_area": round(float(a), 1),
            "mean_nearest_dist": round(float(nd), 2) if np.isfinite(nd) else "",
            "state": state,
            "anomaly": "yes" if (np.isfinite(nd) and nd > nd_hi) else "",
        })

    write_csv(OUT_DIR / "state_summary.csv", rows,
              ["frame", "n_particles", "n_flames", "total_flame_area",
               "mean_nearest_dist", "state", "anomaly"])
    from collections import Counter
    print("[6.6] 状态分布:", dict(Counter(r["state"] for r in rows)))


# ============================================================ 主流程

def run_group(group):
    """对单个分组做耦合分析, 输出到 output/<group>/。"""
    global OUT_DIR
    OUT_DIR = INPUT_DIR / group / "coupling"
    os.makedirs(OUT_DIR, exist_ok=True)

    feats, parts, life = load_data(group)
    print(f"分组 [{group}] 读取: features {len(feats)} 行 / particles {len(parts)} 行 / lifecycle {len(life)} 行")

    # 6.1
    coupled = align_frames(feats, parts)
    print(f"[6.1] 耦合表 {len(coupled)} 行 -> coupled_features.csv")

    # 6.2 ~ 6.6
    spatial_analysis(feats, parts)
    scale_analysis(coupled)
    dynamic_analysis(coupled, parts, feats, life)
    statistical_analysis(parts, feats)
    characterize_state(parts, feats)

    print(f"分组 [{group}] 全部输出已保存至: {OUT_DIR}")


def main():
    groups = list_groups()
    if not groups:
        print("未发现结果分组: 请先运行 python src/main.py analyze")
        return
    for g in groups:
        print("\n" + "=" * 60 + f"\n耦合分析分组: {g}\n" + "=" * 60)
        run_group(g)


if __name__ == "__main__":
    main()
