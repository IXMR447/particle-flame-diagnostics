# -*- coding: utf-8 -*-
"""
尾焰分析主流水线: 读掩码 -> 提取特征 -> 输出 CSV -> 生命周期 -> 图表。

与原始 analyze_flame.py 的 main() 流程一致。
"""

import os

from . import config
from .features import extract_all
from .lifecycle import to_arrays, compute_lifecycle
from .export import (write_features_csv, write_lifecycle_csv,
                     write_particles_csv, write_particle_summary_csv)
from . import particles
from . import plotting


def analyze_group(group):
    """分析单个实验分组, 结果输出到 output/<group>/。"""
    config.set_group(group)
    os.makedirs(config.FLAME_OUT_DIR, exist_ok=True)
    os.makedirs(config.PARTICLE_OUT_DIR, exist_ok=True)
    print(f"分组 [{group}] 输出目录: {config.OUTPUT_DIR} (flames/ particles/ coupling/)")

    flame_files = sorted(f for f in os.listdir(config.FLAME_DIR)
                         if f.lower().endswith(".png"))
    print(f"共 {len(flame_files)} 张火焰掩码待分析")

    rows, particle_dets = extract_all(flame_files)

    # ---- 颗粒速度 + 轨迹汇总 ----
    vel_rows = particles.compute_velocities(particle_dets)
    particle_summary = particles.build_summary(particle_dets)
    write_particles_csv(vel_rows)
    write_particle_summary_csv(particle_summary)

    # ---- 输出特征 CSV ----
    write_features_csv(rows)

    if not rows:
        print("无火焰数据, 跳过图表")
        return

    # ---- 转成数组 ----
    frames, fids, areas, lengths, aspects, cx, cy, tx, ty = to_arrays(rows)

    # ---- 生命周期 + 尖端速度 + 扩张速度 ----
    lifecycle_rows, tip_speed_all, expand_speed_all = compute_lifecycle(
        frames, fids, areas, lengths, tx, ty)

    # ---- 生命周期 CSV ----
    write_lifecycle_csv(lifecycle_rows)

    # ---- 图表 ----
    plotting.plot_all(frames, fids, areas, lengths, aspects, cx, cy, tx, ty,
                      tip_speed_all, expand_speed_all)
    plotting.plot_particles(particle_dets, vel_rows)

    print("\n生命周期汇总:")
    for lc in lifecycle_rows:
        print(f"  火焰{lc['flame_id']}: 帧{lc['start_frame']}~{lc['end_frame']} "
              f"(时长{lc['duration']}), 峰值帧{lc['peak_frame']} 面积{lc['peak_area']}px, "
              f"增长率{lc['grow_rate']} 衰减率{lc['decay_rate']}")

    print("\n颗粒轨迹汇总:")
    for ps in particle_summary:
        print(f"  颗粒{ps['particle_id']}: 帧{ps['first_frame']}~{ps['last_frame']} "
              f"(点数{ps['n_points']}), "
              f"均速{ps.get('mean_speed', '')} 峰值{ps.get('max_speed', '')} px/帧")


def main():
    """遍历所有实验分组逐一分析。"""
    groups = config.list_groups()
    if not groups:
        print("未发现实验分组: 请确认 input/ 下存在 <组名>/flames 与 <组名>/particles 子目录")
        return
    for g in groups:
        print("\n" + "=" * 60 + f"\n分析分组: {g}\n" + "=" * 60)
        analyze_group(g)


if __name__ == "__main__":
    main()
