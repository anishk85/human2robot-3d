"""
Attach an end-effector to the UR5e wrist.

Three choices, and the choice is not cosmetic -- it is the experiment:

  simple          two sliding pads. Fast, fully torque-controlled, matches the
                  rest of this workspace's convention. Good for debugging.
  robotiq_2f85    the real parallel jaw: a four-bar linkage driven through a
                  tendon, with the equality constraints that make the pads stay
                  parallel. 85 mm stroke. What a UR5e actually ships with.
  shadow_hand     24-DoF anthropomorphic hand. The point of including it is
                  that the human demonstration contains finger motion a
                  parallel jaw cannot reproduce by construction; a hand can.
                  Running the same retarget on both is a direct measurement of
                  how much of the gap is the END-EFFECTOR rather than the arm.

MuJoCo 3.x composes models with <attach>, which pulls in the sub-model's
bodies, tendons, equality constraints and actuators under a prefix. That is why
these are attached rather than hand-copied: the 2f85 linkage is three equality
constraints and a tendon, and transcribing it by hand is how you get a gripper
that looks right and grips wrong.
"""
import argparse
import re
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[1]
MENAGERIE = Path.home() / ".cache/robot_descriptions/mujoco_menagerie"

# tcp: where the grasp happens, in the attachment_site frame (z = along the
# tool's approach direction). For the menagerie models this is read off their
# own reference site where they provide one.
EE = {
    "robotiq_2f85": {
        "file": "robotiq_2f85/2f85.xml",
        "body": "base_mount",
        "prefix": "rq_",
        "tcp_site": "rq_pinch",
        "actuators": ["rq_fingers_actuator"],
        "stroke_mm": 85,
    },
    "shadow_hand": {
        "file": "shadow_hand/right_hand.xml",
        "body": "rh_forearm",
        "prefix": "sh_",
        # the hand has no single grasp site; put one at the palm's grasp centre
        "tcp_local": (0.0, -0.01, 0.34),
        "actuators": None,
        "stroke_mm": None,
    },
}

ATTACH = '''
      <frame pos="0 0.1 0" quat="-1 1 0 0">
        <attach model="{name}" body="{body}" prefix="{prefix}"/>{extra}
      </frame>
'''


def build(ee: str, src: Path, out: Path) -> Path:
    spec = EE[ee]
    model = MENAGERIE / spec["file"]
    if not model.exists():
        raise SystemExit(f"{model} not found -- menagerie is not downloaded")

    txt = src.read_text()

    # the sub-model is declared as an asset, then attached inside the wrist
    txt = txt.replace("<asset>", f'<asset>\n    <model name="{ee}" file="{model}"/>', 1)

    extra = ""
    if spec.get("tcp_local"):
        x, y, z = spec["tcp_local"]
        extra = (f'\n        <site name="tcp" pos="{x} {y} {z}" size="0.006" '
                 f'rgba="0.2 0.8 0.9 1"/>')
    block = ATTACH.format(name=ee, body=spec["body"], prefix=spec["prefix"], extra=extra)

    # insert after the attachment_site element, whose spelling differs between
    # the two arm variants (" />" vs "/>")
    m = re.search(r'<site name="attachment_site"[^>]*?/>', txt)
    if not m:
        raise SystemExit("attachment_site not found in " + str(src))
    txt = txt[:m.end()] + block + txt[m.end():]

    out.write_text(txt)
    m = mujoco.MjModel.from_xml_path(str(out))
    tcp = spec.get("tcp_site", "tcp")
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, tcp)
    acts = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    print(f"wrote {out.relative_to(ROOT)}")
    print(f"  {m.nbody} bodies, {m.njnt} joints, {m.nu} actuators, "
          f"{m.ntendon} tendons, {m.neq} equality constraints")
    print(f"  tcp site '{tcp}': {'present' if sid >= 0 else 'MISSING'}")
    print(f"  actuators: {acts}")
    if spec["stroke_mm"]:
        print(f"  stroke {spec['stroke_mm']} mm vs the box's 86.4 mm grip face "
              f"-> {'fits' if spec['stroke_mm'] >= 86.4 else 'DOES NOT FIT'}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ee", choices=sorted(EE), default="robotiq_2f85")
    ap.add_argument("--base", type=Path, default=ROOT / "robots/ur5e/ur5e_torque.xml")
    a = ap.parse_args()
    build(a.ee, a.base, ROOT / f"robots/ur5e/ur5e_torque_{a.ee}.xml")


if __name__ == "__main__":
    main()
