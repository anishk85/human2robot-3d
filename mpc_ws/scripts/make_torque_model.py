"""
Generate a TORQUE-controlled UR5e from the menagerie model.

Why this exists
---------------
mujoco_menagerie ships the UR5e with position actuators:

    <general gaintype="fixed" biastype="affine" gainprm="2000" biasprm="0 -2000 -400"/>
      =>  force = 2000*(ctrl - q) - 400*qdot

i.e. a stiff PD controller (kp=2000, kd=400) baked into the plant. If we leave
it, MuJoCo runs its own position loop underneath whatever we write, and our
computed-torque / MPC torques are not what reaches the joints. Every result
would be about menagerie's PD gains, not our controller.

This script rewrites the <actuator> block as plain <motor> actuators, so
ctrl[i] IS the joint torque, and preserves each actuator's forcerange.

Run:  python scripts/make_torque_model.py
Out:  robots/ur5e/ur5e_torque.xml, robots/ur5e/scene_torque.xml
"""
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "robots/ur5e/ur5e.xml"

# class -> forcerange, read off the menagerie defaults. Asserted below.
CLASS_FORCE = {"size3": 150.0, "size3_limited": 150.0, "size1": 28.0}


def main() -> None:
    tree = ET.parse(SRC)
    root = tree.getroot()

    act = root.find("actuator")
    if act is None:
        raise RuntimeError("no <actuator> block in source model")

    specs = []
    for a in list(act):
        cls = a.get("class")
        joint = a.get("joint")
        name = a.get("name")
        if joint is None:
            raise RuntimeError(f"actuator {name} has no joint= ; cannot convert")
        if cls not in CLASS_FORCE:
            raise RuntimeError(f"unknown actuator class {cls!r} on {name}")
        specs.append((name, joint, CLASS_FORCE[cls]))

    # Replace every actuator with a direct torque source.
    for a in list(act):
        act.remove(a)
    for name, joint, fmax in specs:
        ET.SubElement(act, "motor", {
            "name": name,
            "joint": joint,
            "gear": "1",
            "ctrlrange": f"{-fmax} {fmax}",
            "forcerange": f"{-fmax} {fmax}",
        })

    # The 'home' keyframe carries ctrl= values meant for POSITION actuators.
    # Under torque control those would be interpreted as N·m. Zero them.
    for key in root.iter("key"):
        if key.get("ctrl") is not None:
            key.set("ctrl", " ".join("0" for _ in specs))

    out = SRC.parent / "ur5e_torque.xml"
    ET.indent(tree, space="  ")
    tree.write(out, encoding="unicode")
    print(f"wrote {out.relative_to(ROOT)}")
    for name, joint, fmax in specs:
        print(f"  motor {name:<14} -> {joint:<20} +/- {fmax:g} N.m")

    # Scene = torque arm + floor/light, for simulation and rendering.
    scene = SRC.parent / "scene_torque.xml"
    scene.write_text(
        (SRC.parent / "scene.xml").read_text().replace('file="ur5e.xml"', 'file="ur5e_torque.xml"')
    )
    print(f"wrote {scene.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
