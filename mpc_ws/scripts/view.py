"""
MeshCat viewer for the Pinocchio model — for LOOKING AT KINEMATICS.

    python scripts/view.py                 # neutral pose
    python scripts/view.py --posture home  # a named posture from the config
    python scripts/view.py --sweep 2       # sweep joint 2 through its range

Then open http://127.0.0.1:7000/static/ in a browser.

This renders a configuration q. It does NOT simulate — there is no contact, no
friction, no integrator. Use it to answer "is my frame where I think it is?".
For dynamics, the plant is MuJoCo.
"""
import argparse
import time

import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.robot_model import load, ROOT


def build_viewer(arm):
    path = str(ROOT / arm.cfg["model"])
    visual = pin.buildGeomFromMJCF(arm.model, path, pin.GeometryType.VISUAL)
    collision = pin.buildGeomFromMJCF(arm.model, path, pin.GeometryType.COLLISION)
    viz = MeshcatVisualizer(arm.model, collision, visual)
    viz.initViewer(open=False)
    viz.loadViewerModel()
    return viz


def draw_frame(viz, name: str, placement: pin.SE3, size: float = 0.15) -> None:
    """Draw an RGB triad at an SE3 pose, so you can SEE the frame convention."""
    import meshcat.geometry as g
    import meshcat.transformations as tf
    axes = {"x": ([1, 0, 0], 0xFF0000), "y": ([0, 1, 0], 0x00FF00), "z": ([0, 0, 1], 0x0000FF)}
    for label, (direction, color) in axes.items():
        node = viz.viewer[f"frames/{name}/{label}"]
        node.set_object(
            g.Line(
                g.PointsGeometry(np.array([[0, 0, 0], np.array(direction) * size]).T.astype(np.float32)),
                g.MeshBasicMaterial(color=color),
            )
        )
        T = np.eye(4)
        T[:3, :3] = placement.rotation
        T[:3, 3] = placement.translation
        node.set_transform(T)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="ur5e")
    ap.add_argument("--posture", default=None, help="named posture from the config")
    ap.add_argument("--sweep", type=int, default=None, help="joint index to sweep")
    args = ap.parse_args()

    arm = load(args.robot)
    viz = build_viewer(arm)

    q = pin.neutral(arm.model)
    if args.posture:
        q = np.array(arm.cfg["postures"][args.posture], dtype=float)

    viz.display(q)
    print(f"open  http://127.0.0.1:7000/static/")

    # Show where the controlled frame actually is — this is how you catch a
    # wrong ee_frame in one look instead of three days of debugging.
    pin.forwardKinematics(arm.model, arm.data, q)
    pin.updateFramePlacements(arm.model, arm.data)
    draw_frame(viz, arm.cfg["ee_frame"], arm.data.oMf[arm.ee_frame_id])
    draw_frame(viz, "world", pin.SE3.Identity(), size=0.25)
    print(f"ee_frame '{arm.cfg['ee_frame']}' at {arm.data.oMf[arm.ee_frame_id].translation}")

    if args.sweep is not None:
        j = args.sweep
        lo = arm.model.lowerPositionLimit[j]
        hi = arm.model.upperPositionLimit[j]
        lo, hi = max(lo, -np.pi), min(hi, np.pi)
        print(f"sweeping joint {j} ({arm.model.names[j + 1]}) over [{lo:.2f}, {hi:.2f}]")
        try:
            while True:
                for a in np.concatenate([np.linspace(lo, hi, 60), np.linspace(hi, lo, 60)]):
                    q[j] = a
                    viz.display(q)
                    pin.forwardKinematics(arm.model, arm.data, q)
                    pin.updateFramePlacements(arm.model, arm.data)
                    draw_frame(viz, arm.cfg["ee_frame"], arm.data.oMf[arm.ee_frame_id])
                    time.sleep(0.02)
        except KeyboardInterrupt:
            print("\nstopped")
    else:
        input("press Enter to quit...")


if __name__ == "__main__":
    main()
