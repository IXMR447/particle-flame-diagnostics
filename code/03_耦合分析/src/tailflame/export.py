# -*- coding: utf-8 -*-
"""CSV 输出(字段顺序、编码与原始脚本一致: utf-8-sig)。"""

import csv
import os

from . import config


def write_features_csv(rows):
    fields = config.FEATURE_FIELDS
    if config.is_calibrated():
        fields = config.FEATURE_FIELDS + config.FEATURE_FIELDS_PHYSICAL
    path = os.path.join(config.FLAME_OUT_DIR, "features.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"特征表已保存: {path}")


def write_lifecycle_csv(lifecycle_rows):
    path = os.path.join(config.FLAME_OUT_DIR, "lifecycle.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=config.LIFECYCLE_FIELDS)
        w.writeheader()
        w.writerows(lifecycle_rows)
    print(f"生命周期表已保存: {path}")


def write_particles_csv(rows):
    fields = config.PARTICLE_FIELDS
    if config.is_calibrated():
        fields = config.PARTICLE_FIELDS + config.PARTICLE_FIELDS_PHYSICAL
    path = os.path.join(config.PARTICLE_OUT_DIR, "particles.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"颗粒速度表已保存: {path}")


def write_particle_summary_csv(rows):
    fields = config.PARTICLE_SUMMARY_FIELDS
    if config.is_calibrated():
        fields = config.PARTICLE_SUMMARY_FIELDS + config.PARTICLE_SUMMARY_FIELDS_PHYSICAL
    path = os.path.join(config.PARTICLE_OUT_DIR, "particle_summary.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"颗粒轨迹汇总已保存: {path}")
