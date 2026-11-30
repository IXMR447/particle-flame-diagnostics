import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def interpolate_track(points, deleted):
    by_frame = {int(p["frame"]): p for p in points}
    restored = []
    for frame in deleted:
        left = max((f for f in by_frame if f < frame), default=None)
        right = min((f for f in by_frame if f > frame), default=None)
        if left is None or right is None:
            continue
        t = (frame - left) / (right - left)
        x = float(by_frame[left]["x"]) * (1 - t) + float(by_frame[right]["x"]) * t
        y = float(by_frame[left]["y"]) * (1 - t) + float(by_frame[right]["y"]) * t
        restored.append((frame, x, y))
    return restored


def experiment2(base, out):
    rows = read_csv(os.path.join(base, "particles", "particles.csv"))
    tracks = defaultdict(list)
    for r in rows: tracks[int(r["particle_id"])].append(r)
    cases = []
    for gap in (1, 2, 3, 4):
        for pid, pts in tracks.items():
            frames = sorted(int(p["frame"]) for p in pts)
            if len(frames) < 15 or frames[-1] - frames[0] < gap + 4: continue
            start = frames[0] + 4
            deleted = list(range(start, start + gap))
            if deleted[-1] >= frames[-1]: continue
            byf = {int(p["frame"]): p for p in pts}
            restored = interpolate_track(pts, deleted)
            errors = [float(np.hypot(x - float(byf[f]["x"]), y - float(byf[f]["y"]))) for f, x, y in restored]
            speed_errors = []
            for f, x, y in restored:
                if f > frames[0] and f < frames[-1]:
                    prev, nxt = byf.get(f - 1), byf.get(f + 1)
                    if prev and nxt:
                        true_speed = float(np.hypot(float(byf[f]["vx"] or 0), float(byf[f]["vy"] or 0)))
                        est_speed = float(np.hypot(float(nxt["x"]) - float(prev["x"]), float(nxt["y"]) - float(prev["y"])) / 2)
                        speed_errors.append(abs(est_speed - true_speed))
            cases.append({"gap_frames": gap, "particle_id": pid, "case_start": start,
                          "reconnect_success": int(len(restored) == gap),
                          "mean_position_error_px": float(np.mean(errors)) if errors else "",
                          "mean_speed_error_px_per_frame": float(np.mean(speed_errors)) if speed_errors else "",
                          "fragment_count_no_reconnect": 2,
                          "fragment_count_recovered": 1 if len(restored) == gap else 2,
                          "interpolated_frames": ";".join(str(f) for f, _, _ in restored)})
    summary=[]
    for gap in (1,2,3,4):
        c=[x for x in cases if x["gap_frames"]==gap]
        summary.append({"gap_frames":gap,"case_count":len(c),
                        "reconnect_success_rate":float(np.mean([x["reconnect_success"] for x in c])) if c else 0,
                        "mean_position_error_px":float(np.mean([x["mean_position_error_px"] for x in c])) if c else "",
                        "mean_speed_error_px_per_frame":float(np.mean([x["mean_speed_error_px_per_frame"] for x in c])) if c else "",
                        "fragment_count_no_reconnect":2,"fragment_count_recovered":1})
    write_csv(os.path.join(out,"tracking_recovery_cases.csv"), cases, list(cases[0].keys()))
    write_csv(os.path.join(out,"tracking_recovery_table.csv"), summary, list(summary[0].keys()))
    pid=max(tracks, key=lambda p: len(tracks[p])); pts=tracks[pid]; byf={int(p["frame"]):p for p in pts}; gap=3; start=frames0=min(int(p["frame"]) for p in pts)+8; deleted=list(range(start,start+gap)); restored=interpolate_track(pts,deleted)
    plt.figure(figsize=(6,4)); plt.plot([float(p["x"]) for p in pts],[float(p["y"]) for p in pts],"k.-",label="complete"); plt.scatter([float(byf[f]["x"]) for f in deleted],[float(byf[f]["y"]) for f in deleted],c="r",label="deleted truth"); plt.scatter([x for _,x,_ in restored],[y for _,_,y in restored],c="b",marker="x",label="estimated"); plt.gca().invert_yaxis(); plt.legend(); plt.xlabel("x (px)"); plt.ylabel("y (px)"); plt.tight_layout(); plt.savefig(os.path.join(out,"tracking_recovery_comparison.png"),dpi=160); plt.close()


def experiment3(base, out):
    particles=read_csv(os.path.join(base,"particles","particles.csv")); features=read_csv(os.path.join(base,"flames","features.csv")); life=read_csv(os.path.join(base,"flames","lifecycle.csv")); timing=read_csv(os.path.join(base,"coupling","timing_summary.csv"))
    first=defaultdict(list)
    for r in particles: first[int(r["particle_id"])].append(int(r["frame"]))
    fby=defaultdict(list)
    for r in features: fby[int(r["flame_id"])].append(r)
    events=[]
    for i,r in enumerate(life):
        fid=int(r["flame_id"]); t=next((x for x in timing if int(x["flame_id"])==fid),{})
        near=int(t.get("nearby_particle_first_frame",0) or 0)
        vals=fby[fid]; speeds=[float(x["nearest_dist"]) for x in vals if x.get("nearest_dist") not in ("",None)]
        events.append({"event_id":i,"flame_id":fid,"particle_first_frame":near,"flame_start_frame":int(r["start_frame"]),"peak_frame":int(r["peak_frame"]),"end_frame":int(r["end_frame"]),"ignition_lag":t.get("ignition_lag","") if t else "","timing_available":int(bool(t)),"duration":int(r["duration"]),"peak_flame_area":float(r["peak_area"]),"grow_rate":float(r["grow_rate"]),"decay_rate":float(r["decay_rate"]),"mean_nearest_dist":float(np.mean(speeds)) if speeds else ""})
    write_csv(os.path.join(out,"event_summary.csv"),events,list(events[0].keys()))
    plt.figure(figsize=(7,4));
    for e in events: plt.plot([e["flame_start_frame"],e["peak_frame"],e["end_frame"]],[0.2+e["event_id"]]*3,"o-",label=f"flame {e['flame_id']}")
    plt.yticks([]); plt.xlabel("frame"); plt.title("Particle-flame event timeline"); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(out,"event_timeline.png"),dpi=160); plt.close()
    plt.figure(figsize=(5,4)); plt.scatter([e["duration"] for e in events],[e["peak_flame_area"] for e in events]); plt.xlabel("duration (frame)"); plt.ylabel("peak flame area (px^2)"); plt.tight_layout(); plt.savefig(os.path.join(out,"peak_area_vs_duration.png"),dpi=160); plt.close()
    lags=[int(e["ignition_lag"]) for e in events if e["timing_available"]]; plt.figure(figsize=(5,4));
    if lags:
        plt.hist(lags,bins=range(min(lags),max(lags)+2),align="left"); plt.axvline(np.median(lags),color="r",label=f"median={np.median(lags):.1f}"); plt.legend()
    plt.xlabel("ignition lag (frame)"); plt.ylabel("events"); plt.tight_layout(); plt.savefig(os.path.join(out,"ignition_lag_distribution.png"),dpi=160); plt.close()


def main():
    p=argparse.ArgumentParser(); p.add_argument("--base",required=True); p.add_argument("--out",required=True); p.add_argument("--masks-json",default=None); p.add_argument("--gt-dir",default=None); a=p.parse_args(); experiment2(a.base,os.path.join(a.out,"tracking_recovery")); experiment3(a.base,os.path.join(a.out,"event_analysis"));
    if a.masks_json and a.gt_dir:
        data=json.load(open(a.masks_json,encoding="utf-8")); data=data.get("frames",data); gt=set(x for x in os.listdir(a.gt_dir) if x.endswith("_mask.png")); keys=set(data); write_csv(os.path.join(a.out,"input_alignment_audit.csv"),[{"gt_frame_count":len(gt),"upstream_frame_count":len(keys),"overlap_count":len({x[:-len("_mask.png")]+".bmp" for x in gt}&keys),"gt_first":min(gt) if gt else "","upstream_first":min(keys) if keys else ""}], ["gt_frame_count","upstream_frame_count","overlap_count","gt_first","upstream_first"])
    print(a.out)

if __name__=="__main__": main()
