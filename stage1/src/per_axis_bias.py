"""Per-axis shared fraction, which is what "weighted by axis confidence" in the loop needs.

The loop corrects the robot's trajectory by the difference between the two observed trajectories,
weighted by how much it trusts each axis. That weight is not a free parameter: for each axis the
shared fraction f decides whether differencing helps at all, and the gain that minimises the
steady-state error follows from it.

With gain k on an axis of shared fraction f, the loop settles at sigma*sqrt(2(1-f)/(2-k)) against
an open-loop sigma, so the axis is worth correcting only when f > 1/2, and the gain is bounded
below by how fast the loop must converge: R retries need roughly (1-k)^R small, which for the two
to five retries in the diagram puts k near 0.5 to 0.6. The recommendation per axis is therefore
k = 0.6 where f > 0.5 and k = 0 elsewhere, since on a low-f axis the correction is subtracting two
independent errors and makes things worse.

Errors are resolved both in the camera frame, where depth is the axis monocular methods get wrong,
and in the object's own frame, where a systematic misreading of the shape would live.
"""
from __future__ import annotations

import pickle

import cv2
import numpy as np

from shared_bias import ang, cache_path

TOL = (15.0, 0.05)
K_RETRY = 0.6


def pairs_of(rows, rot_tol, pos_tol):
    out = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            if a["seq"] == b["seq"]:
                continue
            if ang(a["R_gt"].T @ b["R_gt"]) > rot_tol or \
               np.linalg.norm(a["t_gt"] - b["t_gt"]) > pos_tol:
                continue
            out.append((a, b))
    return out


def frac(a: np.ndarray, b: np.ndarray) -> float:
    """Share of this component's squared error that cancels when the two are differenced."""
    return 1.0 - float(np.mean((a - b) ** 2)) / float(np.mean(a ** 2) + np.mean(b ** 2))


def components(pairs):
    """Error components for each member of every pair, in both frames."""
    out = {}
    # position, camera frame: e_t is stored in the body frame, so rotate it back
    for lbl, fn in (("cam", lambda r: r["R_gt"] @ r["e_t"]),
                    ("body", lambda r: r["e_t"])):
        A = np.array([fn(a) for a, _ in pairs])
        B = np.array([fn(b) for _, b in pairs])
        out[f"pos_{lbl}"] = (A, B)
    # rotation, as a rotation vector in the object's own frame
    A = np.array([cv2.Rodrigues(a["E"])[0].ravel() for a, _ in pairs])
    B = np.array([cv2.Rodrigues(b["E"])[0].ravel() for _, b in pairs])
    out["rot_body"] = (np.degrees(A), np.degrees(B))
    return out


def main() -> None:
    print(f"Frames matched to {TOL[0]:.0f} degrees and {TOL[1]*100:.0f} cm.")
    print("f is the share of that axis's squared error that cancels on differencing.")
    print("k is the gain the loop should use on that axis, 0.6 where f > 0.5, else 0.\n")

    for side in ("right", "left"):
        p = cache_path(side)
        if not p.exists():
            continue
        rows = pickle.loads(p.read_bytes())
        pr = pairs_of(rows, *TOL)
        if len(pr) < 10:
            print(f"{side}: too few pairs")
            continue
        comp = components(pr)
        print(f"--- {side} hand, {len(pr)} pairs ---")
        print(f"{'quantity':14} {'axis':6} {'single':>9} {'differenced':>12} {'f':>7} {'k':>5} "
              f"{'expected':>10}")
        print("-" * 70)
        for key, names, unit in (("pos_cam", ("x", "y", "depth"), "mm"),
                                 ("pos_body", ("1", "2", "3"), "mm"),
                                 ("rot_body", ("rx", "ry", "rz"), "deg")):
            A, B = comp[key]
            s = 1000.0 if unit == "mm" else 1.0
            for i, nm in enumerate(names):
                f = frac(A[:, i], B[:, i])
                single = np.sqrt(np.mean(A[:, i] ** 2)) * s
                diff = np.sqrt(np.mean((A[:, i] - B[:, i]) ** 2)) * s
                k = K_RETRY if f > 0.5 else 0.0
                exp = single * np.sqrt(2 * max(1 - f, 0) / (2 - k)) if k else single
                print(f"{key:14} {nm:6} {single:7.1f}{unit:2} {diff:10.1f}{unit:2} "
                      f"{f:+7.2f} {k:5.2f} {exp:8.1f}{unit:2}")
        print()

    print("Read: an axis is worth correcting only where f > 0.5. 'expected' is where the loop")
    print("settles on that axis with the stated gain; where k is 0 the loop leaves it alone and")
    print("the axis keeps its open-loop error rather than being made worse.")


if __name__ == "__main__":
    main()
