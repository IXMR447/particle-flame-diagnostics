import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import PROJECT
from .io_utils import latest_run_dir


SURFACE = "#fcfcfb"
SERIES = "#2a78d6"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"


def analyze_combustion(run_dir=None, dataset=None):
    if run_dir is None:
        base = os.path.join(PROJECT.output_dir, dataset) if dataset else PROJECT.output_dir
        run_dir = latest_run_dir(base)
    csv_path = os.path.join(run_dir, "correspondence.csv")
    with open(csv_path, encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    print(f"Analysis directory: {run_dir}\n")

    per_frame = {}
    for row in rows:
        frame = int(row["filename"].split(".")[0])
        data = per_frame.setdefault(frame, {"particles": 0, "burning": 0, "flame_area": 0})
        data["particles"] += 1
        if row["has_flame"] == "1":
            data["burning"] += 1
            data["flame_area"] += int(row["flame_area"])

    frames = sorted(per_frame)
    if not frames:
        raise ValueError(f"No particle rows found in {csv_path}")
    areas = [per_frame[frame]["flame_area"] for frame in frames]
    burning = [per_frame[frame]["burning"] for frame in frames]
    particles = [per_frame[frame]["particles"] for frame in frames]

    n_particles = sum(particles)
    n_burning = sum(burning)
    peak_area = max(areas)
    peak_frame = frames[areas.index(peak_area)]

    print("================ Flame association statistics ================")
    print(f"Total particles:          {n_particles}")
    print(f"Particles with flame:     {n_burning}")
    print(f"Particles without flame:  {n_particles - n_burning}")
    print(f"Frames with flame:        {sum(1 for area in areas if area > 0)} / {len(frames)}")
    print(f"Peak flame area:          {peak_area} px (frame {peak_frame})")

    summary_csv = os.path.join(run_dir, "per_frame_summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "particles", "has_flame", "flame_area"])
        for i, frame in enumerate(frames):
            writer.writerow([frame, particles[i], burning[i], areas[i]])
    print(f"Per-frame summary saved: {summary_csv}")

    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(frames, areas, color=SERIES, linewidth=2, solid_capstyle="round", solid_joinstyle="round")
    ax.fill_between(frames, areas, color=SERIES, alpha=0.10, linewidth=0)
    ax.annotate(f"{peak_area} px", xy=(peak_frame, peak_area), xytext=(peak_frame, peak_area + 400), color=SECONDARY, fontsize=9, ha="center")
    ax.set_xlim(0, frames[-1])
    ax.set_ylim(0, max(areas) * 1.25 if max(areas) > 0 else 1)
    ax.set_xlabel("Frame", color=SECONDARY, fontsize=10)
    ax.set_ylabel("Flame area (px)", color=SECONDARY, fontsize=10)
    ax.set_title("Combustion intensity over time (assigned flame area)", color=INK, fontsize=12, loc="left", pad=12)
    ax.grid(True, color=GRID, linewidth=1, axis="y")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)
        ax.spines[spine].set_linewidth(1)
    ax.tick_params(colors=MUTED, labelsize=9)

    fig.tight_layout()
    out_path = os.path.join(run_dir, "combustion_trend.png")
    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"Trend chart saved: {out_path}")
    return summary_csv, out_path
