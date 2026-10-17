"""Quality report on a stage-1 npz: the acceptance gates, measured rather than eyeballed."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def report(path: Path) -> dict:
    d = np.load(path)
    pos, ap, grasp, valid = d["tcp_pos"], d["aperture"], d["grasp"], d["valid"]
    cloud, scale = d["cloud"], float(d["scale"])
    fps = float(d["fps"])
    T = len(pos)

    v = valid.astype(bool)
    iv = np.flatnonzero(v)
    step = (np.array([np.linalg.norm(pos[b] - pos[a]) / (b - a) for a, b in zip(iv[:-1], iv[1:])])
            if len(iv) > 1 else np.array([0.0]))
    # jerk proxy: second difference of position, in mm per frame^2
    jerk = np.linalg.norm(np.diff(pos[v], n=2, axis=0), axis=1) * 1e3 if v.sum() > 2 else np.array([0.0])
    # a run of consecutive valid frames tells us whether tracking actually held
    runs, cur = [], 0
    for x in v:
        cur = cur + 1 if x else 0
        runs.append(cur)
    # how full is the observation? all-zero rows mean the ROI crop found nothing
    nonempty = (np.abs(cloud).sum(-1) > 0).sum(-1)
    # only valid frames can be expected to carry an observation; invalid ones are zero by design
    nonempty_valid = nonempty[v] if v.any() else np.array([0])
    grasp_ivl = []
    i = 0
    while i < T:
        if grasp[i]:
            j = i
            while j < T and grasp[j]:
                j += 1
            grasp_ivl.append((round(i / fps, 2), round(j / fps, 2)))
            i = j
        else:
            i += 1

    r = dict(
        frames=T, fps=fps,
        hand_rate=float(v.mean()),
        longest_valid_run=int(max(runs)) if runs else 0,
        depth_scale=scale,
        step_median_mm=float(np.median(step) * 1e3),
        step_p95_mm=float(np.percentile(step, 95) * 1e3),
        step_max_mm=float(step.max() * 1e3),
        jerk_median_mm=float(np.median(jerk)),
        aperture_range=(float(ap[v].min()), float(ap[v].max())) if v.any() else (0, 0),
        grasp_frac=float(grasp.mean()),
        grasp_intervals_s=grasp_ivl,
        cloud_pts_median=float(np.median(nonempty_valid)),
        cloud_empty_frames=int((nonempty_valid < 50).sum()),
        tcp_travel_cm=float(step.sum() * 100),
    )

    print(f"\n=== {path.parent.name} ===")
    print(f"  frames                 {r['frames']} @ {r['fps']:.0f} fps")
    print(f"  hand tracked           {r['hand_rate']*100:.1f}%  (longest unbroken run "
          f"{r['longest_valid_run']} frames = {r['longest_valid_run']/fps:.1f} s)")
    print(f"  depth scale factor     x{r['depth_scale']:.2f}")
    print(f"  TCP step/frame  med/p95/max  {r['step_median_mm']:.1f} / {r['step_p95_mm']:.1f} / "
          f"{r['step_max_mm']:.1f} mm")
    print(f"  TCP jerk median        {r['jerk_median_mm']:.1f} mm/frame^2")
    print(f"  total TCP travel       {r['tcp_travel_cm']:.1f} cm")
    print(f"  aperture range         {r['aperture_range'][0]:.2f} .. {r['aperture_range'][1]:.2f}")
    print(f"  grasp                  {r['grasp_frac']*100:.1f}% of frames, intervals {r['grasp_intervals_s']}")
    print(f"  cloud points in ROI    median {r['cloud_pts_median']:.0f} / 1024 on valid frames, "
          f"empty {r['cloud_empty_frames']}")

    gates = {
        "usable segment >= 2 s": r["longest_valid_run"] >= 2.0 * fps,
        "no TCP jump > 50 mm": r["step_max_mm"] < 50.0,
        "aperture actually varies": (r["aperture_range"][1] - r["aperture_range"][0]) > 0.3,
        "at least one grasp interval": len(grasp_ivl) > 0,
        "ROI cloud rarely empty (valid frames)": r["cloud_empty_frames"] < 0.1 * max(1, int(v.sum())),
    }
    print("  gates:")
    for k, ok in gates.items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {k}")
    r["gates"] = gates
    return r


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("npz", nargs="+"); args = a.parse_args()
    rs = [report(Path(p)) for p in args.npz]
    if len(rs) > 1:
        print(f"\n=== summary over {len(rs)} clips ===")
        print(f"  mean hand-tracked rate {np.mean([x['hand_rate'] for x in rs])*100:.1f}%")
        print(f"  clips passing all gates {sum(all(x['gates'].values()) for x in rs)}/{len(rs)}")
