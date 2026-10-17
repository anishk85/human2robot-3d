"""
Render the arena from every named camera, so framing choices are made once
and reused by every video in the project.

    python scripts/arena_views.py                    # all cameras, home pose
    python scripts/arena_views.py --camera iso --hero # single large render
    python scripts/arena_views.py --scene bench      # with obstacles/props
    python scripts/arena_views.py --view             # live window

Writes data/renders/arena_<camera>.png and arena_contact_sheet.png
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

if "--view" in sys.argv:
    os.environ.pop("MUJOCO_GL", None)
else:
    os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import robot_model as rm  # noqa: E402

OUT = ROOT / "data" / "renders"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=None,
                    help="scene name; omit for the bare arena")
    ap.add_argument("--camera", default=None)
    ap.add_argument("--posture", default="home")
    ap.add_argument("--hero", action="store_true", help="one large render")
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()

    path = (ROOT / "robots/ur5e" /
            (f"arena_{args.scene}.xml" if args.scene else "arena.xml"))
    if not path.exists():
        raise SystemExit(f"{path} not found — run scripts/make_scene.py "
                         f"--scene {args.scene} --base robots/ur5e/arena.xml")

    arm = rm.load("ur5e")
    q = np.array(arm.cfg["postures"][args.posture], float)

    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    d.qpos[:arm.nq] = q
    mujoco.mj_forward(m, d)

    cams = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i)
            for i in range(m.ncam)]
    print(f"{path.name}: {m.ngeom} geoms, {m.nlight} lights, "
          f"cameras {cams}")

    if args.view:
        # NB: "import mujoco.viewer" inside a function rebinds the local name
        # `mujoco`, shadowing the module-level import for the WHOLE function —
        # including lines above it. Import the submodule under its own name.
        from mujoco import viewer as mj_viewer
        print("opening viewer — close the window to exit")
        with mj_viewer.launch_passive(m, d) as v:
            import time
            while v.is_running():
                mujoco.mj_forward(m, d)
                v.sync()
                time.sleep(0.02)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    if args.hero:
        cam = args.camera or "iso"
        r = mujoco.Renderer(m, 1080, 1920)
        r.update_scene(d, camera=cam)
        p = OUT / f"arena_hero_{cam}.png"
        Image.fromarray(r.render()).save(p)
        r.close()
        print(f"wrote {p.relative_to(ROOT)}  (1920x1080)")
        return

    todo = [args.camera] if args.camera else cams
    r = mujoco.Renderer(m, 480, 720)
    ims = []
    for c in todo:
        r.update_scene(d, camera=c)
        im = Image.fromarray(r.render())
        im.save(OUT / f"arena_{c}.png")
        ims.append((c, im))
    r.close()

    cols = min(3, len(ims))
    rows = (len(ims) + cols - 1) // cols
    w, h = ims[0][1].size
    sheet = Image.new("RGB", (cols * w, rows * h), "white")
    from PIL import ImageDraw
    for i, (c, im) in enumerate(ims):
        x, y = (i % cols) * w, (i // cols) * h
        sheet.paste(im, (x, y))
        ImageDraw.Draw(sheet).text((x + 10, y + 10), c, fill=(20, 20, 22))
    p = OUT / "arena_contact_sheet.png"
    sheet.save(p)
    print(f"wrote {p.relative_to(ROOT)}  ({len(ims)} views)")


if __name__ == "__main__":
    main()
