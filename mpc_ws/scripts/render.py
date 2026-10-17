"""
Offscreen MuJoCo renders — stills you can look at without a GUI.

    python scripts/render.py                    # a few postures
    python scripts/render.py --sweep 1 --n 6    # sweep one joint

Writes PNGs to data/renders/.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

# Headless rendering: try EGL, fall back to osmesa.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import plant as plant_mod  # noqa: E402
from src import robot_model  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data" / "renders"


def render(plant, q, width=640, height=480, azimuth=135, elevation=-20, distance=2.0):
    plant.set_state(q)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    cam.lookat[:] = [0.0, 0.0, 0.5]
    with mujoco.Renderer(plant.model, height, width) as r:
        r.update_scene(plant.data, camera=cam)
        return r.render()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="ur5e")
    ap.add_argument("--sweep", type=int, default=None)
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    plant = plant_mod.load(args.robot, scene=True)
    arm = robot_model.load(args.robot)

    frames: list[tuple[str, np.ndarray, np.ndarray]] = []
    if args.sweep is None:
        postures = {"neutral": np.zeros(plant.nq)}
        postures.update({k: np.array(v, float) for k, v in arm.cfg.get("postures", {}).items()})
        for name, q in postures.items():
            frames.append((name, q, render(plant, q)))
    else:
        j = args.sweep
        lo = max(arm.model.lowerPositionLimit[j], -np.pi)
        hi = min(arm.model.upperPositionLimit[j], np.pi)
        base = np.array(arm.cfg["postures"]["home"], float)
        for i, a in enumerate(np.linspace(lo, hi, args.n)):
            q = base.copy()
            q[j] = a
            frames.append((f"j{j}_{i:02d}_{a:+.2f}", q, render(plant, q)))

    from PIL import Image
    paths = []
    for name, q, img in frames:
        p = OUT / f"{name}.png"
        Image.fromarray(img).save(p)
        ee = robot_model.forward_kinematics(arm, q).translation
        print(f"{name:<18} ee=[{ee[0]:+.3f} {ee[1]:+.3f} {ee[2]:+.3f}]  -> {p.name}")
        paths.append(p)

    # contact sheet
    ims = [Image.open(p) for p in paths]
    w, h = ims[0].size
    cols = min(3, len(ims))
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), "white")
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % cols) * w, (i // cols) * h))
    sheet_path = OUT / "sheet.png"
    sheet.save(sheet_path)
    print(f"\ncontact sheet: {sheet_path}")


if __name__ == "__main__":
    main()
