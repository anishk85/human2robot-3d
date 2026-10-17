"""
Execute the retargeted human demonstration on the UR5e, in MuJoCo, and measure
how closely the BOX follows the path the human's box took.

The trajectory is object-centric: after the jaws close, the commanded gripper
pose is R_box(t) @ C for the constant C fixed at grasp, so the arm reproduces
what happened to the object rather than what happened to the wrist. See
retarget_demo.py for why -- the wrist orientations are mostly unreachable and
the object poses mostly are.

Continuity is the hard part. Solving each waypoint independently, even with a
nearest-solution preference, lets IK hop between the arm's 8 branches: measured
208.7 deg of joint travel between two adjacent waypoints 0.2 s apart. Here each
waypoint is warm-started from the previous SOLUTION with plain Newton IK, which
cannot jump branches, and a waypoint that cannot be reached on the current
branch is reported rather than silently replaced by one on another branch.
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import collision, control, ik, robot_model as rm  # noqa: E402
from scripts.analyze_demo import RUN, TCP_OFF, load_demo  # noqa: E402
from scripts.cardbox_scene import CardboxScene  # noqa: E402

GATE = np.deg2rad(120)             # above this a step is a branch flip, not a motion
JAW_AXIS, APPROACH_AXIS = 1, 2     # from retarget_demo.py: across the 86 mm face, from above
# Grip force, sized rather than guessed. Holding mass m against gravity through
# two pads with friction mu needs F >= m*g/(2*mu): for the 0.35 kg flask at
# mu=1.6 that is 1.1 N. The old -30 N was 27x that, and it drove the pads 6 mm
# per side INTO a 73 mm bottle -- the "gripper inside the bottle" artefact.
OPEN, CLOSE_TAU = 0.095, -10.0
REST_TOL = 0.012                   # box is "still down" within this of its resting height

# 180 deg turns about each box axis: the cuboid's own symmetry group.
SYM_BOX = [np.eye(3)] + [np.diag([1.0 if i == j else -1.0 for j in range(3)]) for i in range(3)]
# 180 deg about the tool z (finger swap) and about the tool x (opposite side).
SYM_GRASP = [np.eye(3), np.diag([-1.0, -1.0, 1.0]),
             np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0])]


def tool_frame(R_box):
    x = R_box[:, JAW_AXIS]
    z = -R_box[:, APPROACH_AXIS]
    return np.column_stack([x, np.cross(z, x), z])


HAND_SOURCE = False      # set when the tool path comes from the wrist
TOPDOWN = False          # set when the demonstrated orientation is discarded

# Jaws along world y, approach straight down. For the flask -- a cylinder lying
# with its axis along world x -- this closes across the 73 mm diameter, which
# is inside even the real Robotiq 2F-85's 85 mm stroke.
R_TOPDOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def equivalent_tool_frames(R_box):
    """
    Every tool pose that produces the SAME physical grasp on the same box.

    Two independent symmetries compose here:

      grasp    a parallel jaw is unchanged by swapping its two fingers, i.e. by
               a 180 deg turn about the approach axis; and it can come at the
               face from either side, i.e. a 180 deg turn about the jaw axis.

      object   the box is a cuboid, so a 180 deg turn about any of its own axes
               maps it onto itself. (This is the same symmetry that made the
               demonstration look like a 176 deg reorientation when the real
               one is 15 deg.)

    All of these grip identical material at an identical place. Offering the
    whole set to IK is free: it does not change what the robot does to the box,
    only which arm configuration does it -- which is exactly the freedom needed
    to stay on one branch through the carry.
    """
    if TOPDOWN:
        # The demonstrated wrist is 77 degrees off vertical at the grasp, which
        # puts the robot's wrist 5.6 cm above the table and into it. Keep the
        # demonstrated PATH and give up only the orientation, which is the one
        # part a 6-DoF arm cannot follow here.
        return [R_TOPDOWN @ G for G in SYM_GRASP]
    if HAND_SOURCE:
        # The wrist frame IS the tool frame -- it already has the gripper's
        # approach and closing directions baked in by tcp_from_hand. Running it
        # through tool_frame() would reinterpret its axes as a box's, and the
        # cuboid symmetry group does not apply to a hand at all. Only the jaw's
        # own symmetries remain.
        return [R_box @ G for G in SYM_GRASP]
    out = []
    for S in SYM_BOX:
        R = tool_frame(R_box @ S)
        for G in SYM_GRASP:
            out.append(R @ G)
    return out


def plan(arm, cm, seg, verbose=True):
    """Warm-started Newton IK along the object path. Stays on one branch."""
    out, prev, fails, viasym = [], None, [], 0
    # The first waypoint IS the grasp, and it is not optional: if it is skipped,
    # the arm closes its jaws in mid-air at wherever the next feasible waypoint
    # is and the box is never picked up at all. (That is exactly what happened
    # -- the run looked like a 178 mm "tracking error" when in fact the robot
    # never touched the box.) So it gets the full multi-start search, not the
    # warm-started Newton step the rest of the path uses.
    for i, r in enumerate(seg):
        anchor = i == 0
        best = None
        for k, R in enumerate(equivalent_tool_frames(r["obj_R"])):
            tgt = pin.SE3(R, r["obj_p"] - R @ TCP_OFF)
            res = (ik.solve_collision_free(arm, tgt, cm, n_starts=24)
                   if anchor else ik.solve(arm, tgt, q_init=prev))
            if not res.success:
                continue
            step = 0.0 if prev is None else np.abs(res.q - prev).max()
            if step >= GATE:
                # Only a branch change is rejected here. The earlier 45 deg gate
                # also rejected merely FAST motion -- 45 deg in the 0.2 s between
                # waypoints is exactly dq_max -- which threw away two thirds of a
                # path that is perfectly reachable, just quicker than the arm.
                continue
            if not cm.is_free(res.q):
                continue
            if best is None or step < best[0]:
                best = (step, res, k)
        if best is None:
            if anchor:
                raise SystemExit(
                    f"grasp waypoint f{r['frame']} is unreachable in every one of the "
                    f"16 symmetry-equivalent grasps -- nothing downstream is meaningful")
            fails.append(r["frame"])
            continue
        step, res, k = best
        viasym += (k != 0)
        out.append({"frame": r["frame"], "t": r["t"], "q": res.q.copy(),
                    "free": True, "manip": res.manipulability, "sym": k})
        prev = res.q
    if verbose:
        n = len(seg)
        jumps = [np.rad2deg(np.abs(out[i+1]["q"] - out[i]["q"]).max()) for i in range(len(out)-1)]
        print(f"  tracked {len(out)}/{n} waypoints on one branch, collision-free "
              f"({100*len(out)/n:.1f}%); {viasym} used a symmetry-equivalent grasp")
        if jumps:
            print(f"  largest joint step: {max(jumps):.1f} deg  "
                  f"({'continuous' if max(jumps) < 45 else 'DISCONTINUOUS'})")
        if fails:
            print(f"  dropped frames: {fails[:12]}{' ...' if len(fails) > 12 else ''}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--run", default="cardbox", help="run directory under runs/")
    ap.add_argument("--scene", default="cardbox", help="scene config name")
    ap.add_argument("--grip-force", type=float, default=10.0,
                    help="N applied per pad while holding")
    ap.add_argument("--scene-xml", default=None,
                    help="MJCF to load (default robots/ur5e/scene_<scene>.xml)")
    ap.add_argument("--prop", default="cardbox", help="manipulated body name")
    ap.add_argument("--orient", choices=["track", "topdown"], default="track",
                    help="track: reproduce the source orientation. topdown: keep the "
                         "source's POSITIONS but approach from above, for when the "
                         "demonstrated wrist orientation is unreachable.")
    ap.add_argument("--source", choices=["object", "hand"], default="object",
                    help="drive the tool from the tracked OBJECT pose (preferred) or "
                         "from the hand pose (when the object track is unusable)")
    ap.add_argument("--mode", choices=["faithful", "outcome"], default="faithful",
                    help="faithful: track every object pose. "
                         "outcome: reproduce the start, apex and end only.")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=584)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--t0", type=float, default=1.70, help="demo time of the first rendered frame")
    ap.add_argument("--nframes", type=int, default=150)
    a = ap.parse_args()

    import scripts.analyze_demo as ad
    ad.set_run(f"/home/anish/cross-embodiment-gap/runs/{a.run}")
    rows, ev = load_demo()

    if a.source == "hand":
        # Fall back to the wrist when the object track cannot be trusted. On the
        # flask take the object tag is a 40 mm planar marker wrapped around a
        # 73 mm cylinder: it is not planar, so IPPE's planar-PnP assumption is
        # violated and the recovered height jumps 4 cm between frames 0.1 s
        # apart, with only 17% of frames decoding at all. The hand track on the
        # same clip is continuous and 98% complete.
        #
        # The object is then placed at the hand's grasp pose rather than at its
        # own measured pose, which keeps the scene self-consistent: the robot
        # reproduces the hand's motion, and the object is where that hand closed.
        hand = [r for r in rows if r["tcp"] is not None]
        if not hand:
            raise SystemExit("no hand poses in this take")
        for r in hand:
            r["obj_p"], r["obj_R"] = r["tcp"], r["tcp_R"]
        # Monocular wrist depth is the weak link. On this clip WiLoR puts the
        # hand anywhere from -5.6 cm to +33 cm, and a hand working on a table
        # never goes below it. Fed straight through, the commanded tool height
        # dives to -15 cm for long stretches, those waypoints hit the table and
        # are dropped, and the robot ends up nudging the object instead of
        # lifting it. Median-filter the path, then floor it at the height a
        # grasped object can actually reach.
        P = np.array([r["tcp"] for r in hand])
        k = 5
        sm = np.stack([np.median(P[max(0, i - k // 2):i + k // 2 + 1], axis=0)
                       for i in range(len(P))])
        drop = np.abs(sm - P).max(axis=0)
        print(f"wrist path: median filter (k={k}) moved it by at most "
              f"{np.round(drop * 1000).astype(int)} mm per axis")
        for r, q in zip(hand, sm):
            r["tcp"] = q
        rows = hand
        globals()["HAND_SOURCE"] = True
    if a.orient == "topdown":
        globals()["TOPDOWN"] = True
        print("orientation: top-down (the demonstrated wrist orientation is discarded)")
    if a.source == "hand":
        print(f"source=hand: {len(hand)} wrist poses "
              f"({100*len(hand)/len(rows):.0f}% of sampled frames)")

    obj = [r for r in rows if r["obj_p"] is not None]
    # Resting height from the opening plateau, NOT from the global minimum: the
    # tag pose has outliers (one sample reads 2.47 cm), and taking the min put
    # the "grasp" at frame 6 and wrecked the whole plan.
    if a.source == "hand":
        # Height cannot mark the grasp here: the wrist never rests on the table,
        # and the event file for this take was itself derived from the unusable
        # object height (it reports the object "resting" 2.4 cm BELOW the table).
        # The closure signal is measured directly from the hand and is clean.
        cl = np.array([r["closure"] for r in obj])
        hi = cl > 0.5
        run, onset = 0, None
        for i, v in enumerate(hi):
            run = run + 1 if v else 0
            if run >= 4:
                onset = i - 3
                break
        if onset is None:
            raise SystemExit("hand never closes in this take")
        rel = len(obj) - 1
        for j in range(len(obj) - 1, onset, -1):
            if hi[j]:
                rel = j
                break
        f_grasp, f_rel = obj[onset]["frame"], obj[rel]["frame"]
        print(f"closure marks grasp at f{f_grasp} (t={obj[onset]['t']:.2f}s), "
              f"release at f{f_rel} (t={obj[rel]['t']:.2f}s); "
              f"closure {cl.min():.2f}..{cl.max():.2f}")
        seg = [r for r in obj if f_grasp <= r["frame"] <= f_rel][::a.stride]
        print(f"wrist path: {len(seg)} waypoints, "
              f"{seg[0]['t']:.2f}..{seg[-1]['t']:.2f} s")
        rest_z = float(np.median([r["obj_p"][2] for r in obj[:25]]))
        _skip_height_grasp = True
    else:
        _skip_height_grasp = False
        rest_z = float(np.median([r["obj_p"][2] for r in obj[:25]]))
    # Lift onset = first sustained rise, so a single noisy sample cannot trigger it.
    if not _skip_height_grasp:
      hi, run, onset = rest_z + 0.03, 0, None
      for i, r in enumerate(obj):
        run = run + 1 if r["obj_p"][2] > hi else 0
        if run >= 4:
            onset = i - 3
            break
      if onset is None:
        raise SystemExit("no sustained lift found")
    # The grasp itself is the last moment the box is still down.
      f_grasp = max(r["frame"] for r in obj[:onset + 1] if r["obj_p"][2] <= rest_z + 0.01)
      f_rel = ev["release"]["frame"]
      print(f"box rests at {rest_z*100:.2f} cm (fitted half-height 3.79 cm); "
            f"lift onset f{obj[onset]['frame']}, grasp f{f_grasp}, released f{f_rel}")

      seg = [r for r in rows if f_grasp <= r["frame"] <= f_rel and r["obj_R"] is not None]
      seg = seg[::a.stride]
      print(f"object path: {len(seg)} waypoints, {seg[0]['t']:.2f}..{seg[-1]['t']:.2f} s")

    arm = rm.load("ur5e")
    cm = collision.load(arm, a.scene)

    # Align the demonstration to the box that is actually in the simulator.
    #
    # The scene places the box from the frame-0 silhouette fit; the trajectory
    # comes from the tag tracker. Both describe the same cardboard box and they
    # disagree by 18 mm. Driving the gripper to the tracker's pose therefore
    # misses the simulator's box by 18 mm, and with ~7 mm of jaw clearance per
    # side the pads catch a corner and shove it instead of closing on it --
    # which is exactly what the first runs did.
    #
    # What the demonstration actually specifies is the box's MOTION, so anchor
    # that motion to wherever the box really is and carry the rest along:
    #     p' = Ra (p - p_demo0) + p_sim0,   R' = Ra R,   Ra = R_sim0 R_demo0^T
    globals()["CLOSE_TAU"] = -abs(a.grip_force)
    scene_xml = Path(a.scene_xml) if a.scene_xml else ROOT / f"robots/ur5e/scene_{a.scene}.xml"
    probe = CardboxScene(scene=scene_xml)
    globals()["TCP_OFF"] = probe.tcp_off
    print(f"end-effector: {'Robotiq 2F-85' if probe.robotiq else 'simple jaw'}, "
          f"grasp point {np.linalg.norm(probe.tcp_off)*1000:.1f} mm from the wrist, "
          f"stroke {probe.stroke*1000:.0f} mm")
    ctl0 = control.PDGravity(arm, kp=400.0, kd=40.0)
    for _ in range(int(0.5 / probe.model.opt.timestep)):
        probe.step(ctl0.tau(probe.q, probe.dq, probe.q, np.zeros(6), np.zeros(6),
                            probe.model.opt.timestep), close=0.0)
    p_sim0, quat = probe.body_pose(a.prop)
    R_sim0 = np.zeros(9)
    mujoco.mju_quat2Mat(R_sim0, quat)
    R_sim0 = R_sim0.reshape(3, 3)
    p_d0, R_d0 = seg[0]["obj_p"].copy(), seg[0]["obj_R"].copy()
    # Yaw only. The box is tilted 3.9 deg at the grasp in the tracker's estimate
    # and flat in the scene, and a full rotational alignment spreads that 4 deg
    # over the whole 20 cm path -- it dragged the release target to z = 0.9 cm,
    # below the table top. Both frames share the table normal, so align about
    # world z and leave the plane alone.
    if HAND_SOURCE:
        # Translate only. A wrist orientation and a bottle orientation are not
        # the same kind of quantity, and yaw-aligning one to the other spun the
        # whole path 21 degrees for no physical reason.
        full = np.eye(3)
    else:
        full = R_sim0 @ R_d0.T
    yaw = float(np.arctan2(full[1, 0], full[0, 0]))
    # ...and modulo the box's own symmetry. A cuboid is unchanged by a 180 deg
    # turn about z, so a yaw of 175 deg IS a yaw of -5 deg -- but taken at face
    # value it spins the whole demonstrated path half a turn about the grasp
    # point and delivers the box to the wrong side of the table. Fold into
    # (-90, 90].
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    c, sn = np.cos(yaw), np.sin(yaw)
    Ra = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
    for r in seg:
        r["obj_p"] = Ra @ (r["obj_p"] - p_d0) + p_sim0
        r["obj_R"] = Ra @ r["obj_R"]
    if HAND_SOURCE:
        # Floor the path: the grasp point cannot go below the object's own
        # resting height, because the object would be inside the table.
        floor = float(p_sim0[2])
        below = sum(1 for r in seg if r["obj_p"][2] < floor)
        for r in seg:
            r["obj_p"][2] = max(r["obj_p"][2], floor)
        print(f"  floored {below}/{len(seg)} waypoints at the object's resting "
              f"height ({floor*100:.2f} cm)")
    print(f"aligned demo to the simulator's box: moved the path "
          f"{np.linalg.norm(p_sim0 - p_d0)*1000:.1f} mm "
          f"({np.rad2deg(np.linalg.norm(pin.log3(Ra))):.1f} deg)")
    if a.mode == "outcome":
        # Reproduce what the demonstration ACHIEVED rather than every pose it
        # passed through: pick the box up from where the human picked it up,
        # clear the table by as much as the human did, and set it down at the
        # human's release pose with the human's final yaw. The mid-carry
        # acrobatics (the box is turned up on its side to ~85 deg and back) are
        # not part of the task -- the box starts flat and ends flat.
        peak = max(r["obj_p"][2] for r in seg)
        keep = [seg[0]["frame"],
                min(seg, key=lambda r: abs(r["obj_p"][2] - peak))["frame"],
                seg[-1]["frame"]]
        waypts = [r for r in seg if r["frame"] in keep]
        # flatten the carried pose: keep each waypoint's yaw, drop its tilt
        for r in waypts[1:-1]:
            R = r["obj_R"].copy()
            z = np.array([0.0, 0.0, 1.0])
            x = R[:, 0] - z * (R[:, 0] @ z)
            x /= np.linalg.norm(x)
            r["obj_R"] = np.column_stack([x, np.cross(z, x), z])
        seg = waypts
        # Re-time them. Outcome mode keeps only three poses, so inheriting the
        # demonstration's timestamps leaves the robot creeping towards the apex
        # for 10 of the 12 s (the human wandered before lifting) and then doing
        # the entire place after the last rendered frame. The three poses are a
        # summary of the task, not a recording of it, so space them evenly and
        # leave a tail for the release and the settle.
        # 3.0 s of tail: 1.2 for the descend and the jaw close, which run before
        # the first waypoint and push everything after it later, plus 1.5 for
        # the release and the settle, plus a little margin.
        t_end = a.t0 + a.nframes / a.fps - 3.0
        for r, t in zip(seg, np.linspace(seg[0]["t"], t_end, len(seg))):
            r["t"] = float(t)
        print(f"outcome mode: {len(seg)} waypoints "
              f"(grasp, apex at {peak*100:.0f} cm, release), carried flat; "
              f"re-timed over {seg[0]['t']:.1f}..{seg[-1]['t']:.1f} s")

    print("plan (object-centric, warm-started):")
    path = plan(arm, cm, seg)
    if len(path) < 2:
        raise SystemExit("not enough reachable waypoints to execute")

    # Time-scaling. The path is reachable; the human's PACE is not. Stretching
    # the time axis uniformly leaves the geometric path -- and therefore every
    # pose the box passes through -- untouched, and only slows the traverse.
    dq_max = np.asarray(arm.cfg["limits"]["dq_max"], float) * 0.9   # 10% headroom
    speed = max(np.max(np.abs(path[i+1]["q"] - path[i]["q"])
                       / max(path[i+1]["t"] - path[i]["t"], 1e-6) / dq_max)
                for i in range(len(path) - 1))
    scale = max(1.0, float(speed))
    for i, w in enumerate(path):
        w["t_exec"] = path[0]["t"] + (w["t"] - path[0]["t"]) * scale
    print(f"  velocity limits need the path slowed {scale:.2f}x "
          f"({path[-1]['t']-path[0]['t']:.1f} s of demo -> "
          f"{path[-1]['t_exec']-path[0]['t_exec']:.1f} s of robot time)")

    # -- execute -----------------------------------------------------------
    scene = CardboxScene(scene=scene_xml)
    ctl = control.PDGravity(arm, kp=400.0, kd=40.0)
    dt = scene.model.opt.timestep

    # pre-grasp: same tool frame as the first waypoint, backed off 12 cm
    assert path[0]["frame"] == seg[0]["frame"], "grasp anchor lost"
    R0 = tool_frame(seg[0]["obj_R"])
    p0 = seg[0]["obj_p"]
    pre = pin.SE3(R0, p0 - R0[:, 2] * 0.12 - R0 @ TCP_OFF)
    res_pre = ik.solve_collision_free(arm, pre, cm, n_starts=24, prefer_near=path[0]["q"])
    print(f"pre-grasp IK: success={res_pre.success}")

    renderer = cam = None
    frames, shot_times = [], []
    if a.video:
        renderer = mujoco.Renderer(scene.model, a.height, a.width)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.04, 0.52, 0.10]
        cam.distance, cam.azimuth, cam.elevation = 0.95, 132, -20
        shot_times = [a.t0 + i / a.fps for i in range(a.nframes)]

    log = []
    t_demo = seg[0]["t"]          # demo clock; frames are rendered against it
    shot_i = 0

    clock = 1.0      # sim seconds per demo second; set to `scale` while carrying

    def advance(n, q_of_t, jaw, label):
        """Step the sim n ticks, driving the arm to q_of_t(k) and rendering on the demo clock."""
        nonlocal t_demo, shot_i
        for k in range(n):
            q_d = q_of_t(k)
            tau = ctl.tau(scene.q, scene.dq, q_d, np.zeros(6), np.zeros(6), dt)
            if jaw == "grip":
                scene.grip(1.0, force=abs(CLOSE_TAU))
                scene.step(tau)
            else:
                scene.step(tau, close=0.0)
            t_demo += dt / clock
            while renderer is not None and shot_i < len(shot_times) and shot_times[shot_i] <= t_demo:
                renderer.update_scene(scene.data, camera=cam)
                frames.append(renderer.render().copy())
                shot_i += 1
        p, _ = scene.body_pose(a.prop)
        tcp, _ = scene.site(scene.tcp_site)
        log.append((label, t_demo, p.copy()))
        print(f"  {label:12s} t={t_demo:5.2f}s  box {np.round(p, 4)} z={p[2]*100:5.1f}cm"
              f"  jaw {scene.jaw()*1000:5.1f}mm  |tcp-box| {np.linalg.norm(tcp - p)*1000:5.1f}mm")

    # hold still until the demo's grasp moment, so the two clocks line up
    q_start = res_pre.q if res_pre.success else path[0]["q"]
    scene.data.qpos[scene.arm_q] = q_start
    mujoco.mj_forward(scene.model, scene.data)
    t_demo = a.t0
    # Stop waiting APPROACH seconds early. The descend and the jaw close run on
    # the unscaled clock, so waiting until the demonstration's grasp instant and
    # only then reaching down puts the robot a fixed 1.2 s behind the human for
    # the whole rest of the clip -- the two panels of the comparison drift apart
    # and never recover. Finishing the approach at the grasp instant instead
    # means waypoint 0 starts exactly when the human's does.
    APPROACH = 0.8 + 0.4
    lead = max(0.0, seg[0]["t"] - a.t0 - APPROACH)
    advance(int(lead / dt), lambda k: q_start, OPEN, "wait")

    # descend onto the box and close
    n_desc = int(0.8 / dt)
    advance(n_desc, lambda k: q_start + (path[0]["q"] - q_start) * (k + 1) / n_desc, OPEN, "descend")
    advance(int(0.4 / dt), lambda k: path[0]["q"], "grip", "close")

    # follow the object path. The arm moves at its own limited pace; frames are
    # taken on the demo clock so the two panels of the comparison line up.
    clock = scale
    err = []
    for i in range(len(path) - 1):
        qa, qb = path[i]["q"], path[i + 1]["q"]
        n = max(1, int((path[i + 1]["t_exec"] - path[i]["t_exec"]) / dt))
        advance(n, lambda k, qa=qa, qb=qb, n=n: qa + (qb - qa) * (k + 1) / n, "grip",
                f"wp{i+1}")
        want = next(r["obj_p"] for r in seg if r["frame"] == path[i + 1]["frame"])
        err.append(np.linalg.norm(log[-1][2] - want))

    clock = 1.0
    advance(int(0.5 / dt), lambda k: path[-1]["q"], OPEN, "release")
    advance(int(1.0 / dt), lambda k: path[-1]["q"], OPEN, "settle")
    while renderer is not None and len(frames) < a.nframes:
        renderer.update_scene(scene.data, camera=cam)
        frames.append(renderer.render().copy())

    # -- score --------------------------------------------------------------
    demo_end = seg[-1]["obj_p"]   # already aligned
    sim_end = log[-1][2]
    err = np.array(err)
    # In hand mode the reference path is the WRIST, not the object, and the two
    # are not the same quantity: the wrist rides ~9 cm above a bottle lying on
    # the table. Comparing the simulated object against it reports an error that
    # is mostly just that offset, so say what is being compared.
    ref = "the human's wrist path (NOT the object -- see --source hand)" \
        if a.source == "hand" else "the human's object path"
    print(f"\nobject tracking error vs {ref}:")
    print(f"  mean {err.mean()*1000:6.1f} mm   median {np.median(err)*1000:6.1f} mm   "
          f"max {err.max()*1000:6.1f} mm")
    print(f"final box: sim {np.round(sim_end,4)}  demo {np.round(demo_end,4)}  "
          f"-> {np.linalg.norm(sim_end-demo_end)*1000:.1f} mm")
    # Compare against the PROP's own resting height, read from the scene at
    # reset -- not against rest_z, which in hand mode is the wrist's height and
    # made a correctly-placed bottle report "NO".
    settled = abs(sim_end[2] - p_sim0[2]) < 0.02
    print(f"  object back at its resting height ({p_sim0[2]*100:.2f} cm): "
          f"{'yes' if settled else f'NO (z={sim_end[2]*100:.2f} cm)'}")

    json.dump({"tracking_error_mm": {"mean": float(err.mean()*1000),
                                     "median": float(np.median(err)*1000),
                                     "max": float(err.max()*1000)},
               "final_error_mm": float(np.linalg.norm(sim_end-demo_end)*1000),
               "waypoints_tracked": len(path), "waypoints_total": len(seg),
               "time_scale": scale,
               "grasp_frame": int(f_grasp), "release_frame": int(f_rel)},
              open(ad.RUN / "step2/execute_retarget.json", "w"), indent=1)

    if a.video:
        import imageio.v2 as iio
        a.video.parent.mkdir(parents=True, exist_ok=True)
        iio.mimsave(a.video, frames[:a.nframes], fps=a.fps, quality=8)
        print(f"video: {a.video} ({len(frames[:a.nframes])} frames @ {a.fps} fps; "
              f"robot shown at {scale:.1f}x -- real execution is that much slower)")


if __name__ == "__main__":
    main()
