"""Run every remaining experiment, scheduling them against the one GPU.

Most of what is left either needs the GPU for a ViT or a depth network, or needs only numpy. The
GPU jobs cannot overlap: two ViT-Huge models do not fit in 8 GB, and that limit has already cost
this project one silent failure. So GPU jobs are serialised behind a lock and CPU jobs run
alongside them, which is the best use of the machine without risking an out-of-memory part way
through a long run.

Each job writes its own log, so a failure is isolated and the rest of the queue continues. The
summary at the end says which succeeded, which failed and where to look.
"""
from __future__ import annotations

import argparse
import subprocess
import threading
import time
from pathlib import Path

LOGS = Path("../data/out/logs")

# (name, argv, needs_gpu). Order matters only within the GPU queue.
JOBS = [
    # the decisive test: does the tracker's bias survive the hand becoming a gripper, measured
    # on frames where the hand is actually on the object rather than across the table
    ("loop_appearance_grasp",
     ["python3", "loop_appearance_test.py", "--start", "300", "--n", "24", "--step", "6",
      "--robo", "../data/out/robotised_grasp",
      "--out", "../data/out/loop_appearance_grasp.json"], True),

    # does the object fit generalise off the sequence it was built on
    ("object_pose_seq170105",
     ["python3", "object_pose.py", "--seq", "20231025_170105", "--n", "20", "--stride", "35",
      "--out", "../data/out/object_pose_170105.json",
      "--cache", "../data/out/object_pose_170105.pkl"], True),

    # the open question the loop cannot answer: can the object's pose carry the TCP frame better
    # than the hand's own rotation, which has been stuck at about 9 degrees
    ("object_anchored_tcp", ["python3", "object_anchored_tcp.py"], True),

    # occlusion baselines on the other sequences, to see whether 5 percent was particular to one
    ("occlusion_170105",
     ["python3", "occlusion_study.py", "--seq", "20231025_170105",
      "--out", "../data/out/occlusion_170105.json"], False),
    ("occlusion_165502",
     ["python3", "occlusion_study.py", "--seq", "20231025_165502",
      "--out", "../data/out/occlusion_165502.json"], False),

    ("symmetry", ["python3", "symmetry_check.py"], False),
    ("per_axis", ["python3", "per_axis_bias.py"], False),
    ("loop_sim", ["python3", "correction_loop.py"], False),
]


def wait_for_gpu(min_free_mb: int = 5000, timeout_s: int = 3600) -> None:
    """Hold until the card has room, so a queued job cannot collide with one already running."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
            used, total = (int(x) for x in out.split(","))
            if total - used >= min_free_mb:
                return
        except Exception:
            return
        time.sleep(20)


def run(name: str, argv: list[str], results: dict) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{name}.log"
    t0 = time.time()
    with open(log, "w") as fh:
        p = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT)
    # A zero exit status is not enough: several of these scripts return cleanly after printing
    # that they found nothing to do, and a shell pipeline reports the exit code of its last stage,
    # so both have already been mistaken for success in this project.
    txt = log.read_text(errors="ignore")
    empty = [m for m in ("no paired fits", "no frames", "not enough", "too few",
                         "no occluded frames", "Error", "Traceback") if m in txt]
    ok = p.returncode == 0 and not empty
    results[name] = (0 if ok else 1, time.time() - t0, log, empty)
    print(f"[{'ok  ' if ok else 'EMPTY' if p.returncode == 0 else 'FAIL'}] {name}  "
          f"{time.time()-t0:6.0f}s" + (f"  ({empty[0]})" if empty else "") +
          f"  -> {log}", flush=True)


def main(only: str | None) -> None:
    jobs = [j for j in JOBS if not only or only in j[0]]
    gpu = [j for j in jobs if j[2]]
    cpu = [j for j in jobs if not j[2]]
    results: dict = {}

    def gpu_worker():
        for name, argv, _ in gpu:
            wait_for_gpu()
            run(name, argv, results)

    def cpu_worker():
        ts = []
        for name, argv, _ in cpu:
            t = threading.Thread(target=run, args=(name, argv, results))
            t.start()
            ts.append(t)
        for t in ts:
            t.join()

    print(f"{len(gpu)} GPU jobs (serialised), {len(cpu)} CPU jobs (concurrent)\n", flush=True)
    a = threading.Thread(target=gpu_worker)
    b = threading.Thread(target=cpu_worker)
    a.start()
    b.start()
    a.join()
    b.join()

    print("\n--- summary ---")
    for name, (rc, dt, log, why) in sorted(results.items()):
        print(f"{'ok  ' if rc == 0 else 'FAIL'} {name:26} {dt:6.0f}s  {log}"
              + (f"   [{why[0]}]" if why else ""))
    bad = [n for n, (rc, *_rest) in results.items() if rc != 0]
    print(f"\n{len(results)-len(bad)}/{len(results)} produced results"
          + (f"; failed: {', '.join(bad)}" if bad else ""))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--only", default=None)
    args = a.parse_args()
    main(args.only)
