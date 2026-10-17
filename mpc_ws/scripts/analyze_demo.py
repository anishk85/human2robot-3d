"""
Measure the recorded human demonstration against what the UR5e can actually do.

Two separate questions, which are easy to conflate:

  reachability  can the arm put its TCP where the hand was, at the orientation
                the hand had, without leaving the workspace or hitting the
                table? This is a property of the arm and the mount point.

  feasibility   can a PARALLEL JAW reproduce what the hand did to the object?
                A hand can rotate an object between its fingers; two jaws on a
                6-DoF wrist can only rotate it by rotating the whole wrist.

The second is the one that bites on this clip: the box is re-oriented a long
way between grasp and release, and the question is how much of that happened
in the hand rather than through the arm.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import collision, ik, robot_model as rm  # noqa: E402

RUN = Path("/home/anish/cross-embodiment-gap/runs/cardbox")


def set_run(path):
    """Point the loader at another take's run directory."""
    global RUN
    RUN = Path(path)
BASE = np.array([0.30, -0.55, 0.0])     # arm base in the reconstruction's world frame
# The tcp site sits TCP_OFF ahead of attachment_site IN THE TOOL FRAME, so the
# site that IK targets is p_tcp - R @ TCP_OFF. Adding it instead put the wrist
# 17.6 cm the wrong way -- below the table on every top-down grasp.
TCP_OFF = np.array([0.0, 0.0, 0.088])


def load_demo():
    tracks = json.load(open(RUN / "step2/tracks.json"))
    ev = json.load(open(RUN / "step2/events.json"))["cycles"][0]
    rows = []
    for r in tracks:
        o, h = r.get("obj"), r.get("hand")
        rows.append({
            "frame": r["frame"], "t": r["t"],
            "obj_p": np.array(o["centre"]) - BASE if o else None,
            "obj_R": np.array(o["R"]) if o else None,
            "tcp": np.array(h["tcp"]) - BASE if h else None,
            "tcp_R": np.array(h["R"]) if h else None,
            "closure": h["closure"] if h else None,
        })
    return rows, ev


def ang(R):
    """Rotation magnitude of R, in degrees."""
    return float(np.rad2deg(np.linalg.norm(pin.log3(R))))


def main():
    rows, ev = load_demo()
    g, p, rel = ev["grasp"]["frame"], ev["place"]["frame"], ev["release"]["frame"]
    at = lambda f, k: next((r[k] for r in rows if r["frame"] >= f and r[k] is not None), None)

    print(f"demo: grasp f{g} (t={ev['grasp']['t']}s) -> place f{p} -> release f{rel}, "
          f"carried {ev['carried_s']}s, peak {ev['peak_cm']} cm")

    # -- what happened to the OBJECT --------------------------------------
    Rg, Rp = at(g, "obj_R"), at(p, "obj_R")
    pg, pp = at(g, "obj_p"), at(p, "obj_p")
    dR_obj = Rp @ Rg.T
    print(f"\nobject  grasp {np.round(pg,4)} -> place {np.round(pp,4)}  "
          f"({np.linalg.norm(pp-pg)*100:.1f} cm)")
    print(f"        rotation applied to the box: {ang(dR_obj):.1f} deg")

    # -- what happened to the HAND ----------------------------------------
    Rhg, Rhp = at(g, "tcp_R"), at(p, "tcp_R")
    dR_hand = Rhp @ Rhg.T
    print(f"hand    rotation applied to the wrist: {ang(dR_hand):.1f} deg")

    # If the grasp were rigid, box and hand would rotate identically. The
    # residual is what the fingers did that a fixed jaw cannot.
    resid = dR_obj @ dR_hand.T
    print(f"        residual (object rot NOT explained by wrist rot): {ang(resid):.1f} deg")
    print("        -> a parallel jaw must either skip this or regrasp")

    # -- reachability of the carried segment -------------------------------
    arm = rm.load("ur5e")
    cm = collision.load(arm, "cardbox")
    seg = [r for r in rows if g <= r["frame"] <= rel and r["tcp"] is not None]
    print(f"\nreachability over the carried segment ({len(seg)} sampled poses):")

    results = {"full": 0, "pos_only": 0, "blocked": 0, "fail": 0}
    prev = None
    worst = []
    for r in seg:
        tgt = pin.SE3(r["tcp_R"], r["tcp"] - r["tcp_R"] @ TCP_OFF)
        res = ik.solve_collision_free(arm, tgt, cm, n_starts=8, prefer_near=prev)
        if res.success:
            results["full"] += 1
            prev = res.q
        else:
            # relax orientation: keep the position, let the wrist choose
            e = ik.pose_error(arm, res.q, tgt)
            if np.linalg.norm(e[:3]) < 0.005:
                results["pos_only"] += 1
            else:
                results["fail"] += 1
                worst.append((r["frame"], np.linalg.norm(e[:3]) * 1000))
    n = len(seg)
    print(f"  full 6-DoF pose reachable, collision-free : {results['full']:3d}/{n} "
          f"({100*results['full']/n:.1f}%)")
    print(f"  position reached, orientation not          : {results['pos_only']:3d}/{n} "
          f"({100*results['pos_only']/n:.1f}%)")
    print(f"  out of reach                               : {results['fail']:3d}/{n} "
          f"({100*results['fail']/n:.1f}%)")
    if worst:
        print(f"  worst frames: {[(f, round(d)) for f, d in sorted(worst, key=lambda x: -x[1])[:5]]}")

    # -- height profile, for the adapted trajectory ------------------------
    zs = [r["obj_p"][2] for r in rows if g <= r["frame"] <= rel and r["obj_p"] is not None]
    print(f"\nobject height while carried: rest {min(zs)*100:.1f} cm -> peak {max(zs)*100:.1f} cm")
    print(f"transport distance in the plane: {np.linalg.norm((pp-pg)[:2])*100:.1f} cm")


if __name__ == "__main__":
    main()
