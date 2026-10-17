"""Bolt a parallel-jaw gripper onto the UR5e flange.

The arm model ends at `attachment_site`, the tool flange, which is where a real gripper bolts on.
Everything downstream in this project assumes a parallel jaw, because the virtual TCP extracted
from human video is exactly that abstraction: a position, a 6D orientation and one aperture
number. A dexterous hand would need a different retargeting entirely.

Two choices worth stating. The finger actuators are motors rather than position servos, matching
this workspace's rule that the plant must not run a hidden controller underneath ours -- a grasp
is then a commanded force, which is what grasping physically is. And the jaws open to 100 mm
rather than the 85 mm of a Robotiq 2F-85, because the reconstructed box is 86.4 mm across its
shorter horizontal axis and an 85 mm gripper could not close on it at all.

A `tcp` site is placed at the point midway between the fingertips: that is the frame the human
TCP maps onto, and using the flange instead would put every Cartesian target a gripper-length out.
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GRIPPER = """
      <body name="gripper_base" pos="0 0.1 0" quat="-1 1 0 0">
        <inertial mass="0.6" pos="0 0 0.03" diaginertia="0.001 0.001 0.001"/>
        <geom name="gripper_palm" type="box" size="0.035 0.030 0.030" pos="0 0 0.030"
              rgba="0.25 0.25 0.28 1" contype="1" conaffinity="1"/>
        <!--
          qpos = 0 is CLOSED and positive travel moves each pad outward, so the
          aperture is 2*qpos. The pads start 1 mm apart rather than coincident:
          at x = 0 both boxes occupy the same space, and the resulting contact
          shoves them straight through the joint limit (measured: -6 mm each).
        -->
        <body name="finger_left" pos="-0.0065 0 0.060">
          <joint name="finger_left_joint" type="slide" axis="-1 0 0"
                 range="0 0.050" damping="2" armature="0.01"/>
          <inertial mass="0.05" pos="0 0 0.025" diaginertia="2e-5 2e-5 2e-5"/>
          <geom name="finger_left_pad" type="box" size="0.006 0.014 0.028"
                pos="0 0 0.028" rgba="0.15 0.15 0.17 1"
                friction="1.6 0.02 0.001" contype="1" conaffinity="1"
                solimp="0.95 0.99 0.001" solref="0.004 1"/>
        </body>
        <body name="finger_right" pos="0.0065 0 0.060">
          <joint name="finger_right_joint" type="slide" axis="1 0 0"
                 range="0 0.050" damping="2" armature="0.01"/>
          <inertial mass="0.05" pos="0 0 0.025" diaginertia="2e-5 2e-5 2e-5"/>
          <geom name="finger_right_pad" type="box" size="0.006 0.014 0.028"
                pos="0 0 0.028" rgba="0.15 0.15 0.17 1"
                friction="1.6 0.02 0.001" contype="1" conaffinity="1"
                solimp="0.95 0.99 0.001" solref="0.004 1"/>
        </body>
        <!-- the grasp point: midway between the pads, which is what the human TCP maps to -->
        <site name="tcp" pos="0 0 0.088" size="0.006" rgba="0.2 0.8 0.9 1"/>
      </body>
"""

ACTUATORS = """    <motor name="finger_left" joint="finger_left_joint" gear="1"
           ctrlrange="-40 40" forcerange="-40 40"/>
    <motor name="finger_right" joint="finger_right_joint" gear="1"
           ctrlrange="-40 40" forcerange="-40 40"/>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="robots/ur5e/ur5e_torque.xml")
    ap.add_argument("--out", default="robots/ur5e/ur5e_torque_gripper.xml")
    a = ap.parse_args()

    import re
    txt = (ROOT / a.src).read_text()
    # the two arm variants differ only in whitespace before the self-closing slash, so match
    # the element rather than one literal spelling of it
    m_site = re.search(r'<site name="attachment_site"[^>]*/>', txt)
    if not m_site:
        raise SystemExit("attachment_site not found; the arm model changed")
    anchor = m_site.group(0)
    # keep the flange site and hang the gripper off the same frame
    txt = txt.replace(anchor, anchor + GRIPPER, 1)
    txt = re.sub(r"\n(\s*)</actuator>", "\n" + ACTUATORS + r"\1</actuator>", txt, count=1)
    txt = re.sub(r'<mujoco model="[^"]*"', '<mujoco model="ur5e with parallel jaw"', txt, count=1)
    # the home keyframe must grow to cover the two new joints, or MuJoCo rejects it
    txt = re.sub(r'(<key name="home" qpos="[^"]*)"', r'\1 0 0"', txt)
    txt = re.sub(r'(<key name="home"[^>]*ctrl="[^"]*)"', r'\1 0 0"', txt)
    (ROOT / a.out).write_text(txt)
    print(f"wrote {a.out}")

    import mujoco
    m = mujoco.MjModel.from_xml_path(str(ROOT / a.out))
    print(f"loads: {m.nbody} bodies, {m.njnt} joints, {m.nu} actuators")
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    print(f"tcp site id {sid}, max jaw opening "
          f"{2 * m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'finger_left_joint')][1] * 1000:.0f} mm")


if __name__ == "__main__":
    main()
