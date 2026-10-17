"""
Write the obstacle scene into an MJCF, so MuJoCo sees the SAME obstacles the
planner does.

    python scripts/make_scene.py --scene table

Reads  config/scenes/<scene>.yaml   (the single definition)
Writes robots/ur5e/scene_<scene>.xml

Note: the MuJoCo copy gets the TRUE obstacle sizes, with no safety margin.
The margin exists only on the planner side, so that MuJoCo remains an
independent check rather than an echo. If the planner's inflated geometry says
free and MuJoCo's true geometry says collision, we have a real bug — not a
margin artefact.
"""
import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="ur5e")
    ap.add_argument("--scene", default="table")
    ap.add_argument("--base", default=None,
                    help="base MJCF to build on (default: the config's scene)")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config" / f"{args.robot}.yaml").read_text())
    scene = yaml.safe_load(
        (ROOT / "config" / "scenes" / f"{args.scene}.yaml").read_text())

    base = ROOT / (args.base or cfg["scene"])
    tree = ET.parse(base)
    root = tree.getroot()
    world = root.find("worldbody")
    if world is None:
        raise RuntimeError("no <worldbody>")

    # The base scene <include>s the arm by a relative path; keep it working by
    # writing our output next to it.
    stem = Path(args.base).stem if args.base else "scene"
    out = base.parent / f"{stem}_{args.scene}.xml"

    # The base scene puts its floor plane at z = 0, which is the arm's mounting
    # height. A scene that stands the arm on a table therefore has MuJoCo's
    # floor coincident with the table top: visually it z-fights, and physically
    # the sim floor is a metre above where the planner's collision model
    # (ground.z) says it is. Move it so the two engines agree.
    ground = scene.get("ground")
    if ground is not None:
        floor = next((g for g in world.iter("geom") if g.get("name") == "floor"), None)
        if floor is None:
            raise RuntimeError("scene config sets `ground` but the base MJCF has no geom "
                               "named 'floor' to move; drop one or add the other")
        floor.set("pos", f"0 0 {ground['z']}")

    # Props: movable objects, given a free joint so physics applies to them.
    # Obstacles are welded to the world; props can be pushed, lifted, knocked
    # over — which is what makes a manipulation demo look like manipulation.
    for spec in scene.get("props", []):
        battrs = {"name": spec["name"],
                  "pos": " ".join(str(v) for v in spec["pos"])}
        # A prop's resting orientation matters as soon as it is not a box: a
        # bottle lies on its side, and without this it is generated standing
        # upright, which is a different scene from the one recorded.
        if "quat" in spec:
            battrs["quat"] = " ".join(str(v) for v in spec["quat"])
        body = ET.SubElement(world, "body", battrs)
        ET.SubElement(body, "freejoint", {"name": f"{spec['name']}_free"})
        attrs = {"name": spec["name"], "type": spec["type"],
                 "rgba": " ".join(str(v) for v in spec.get("rgba", [0.8, 0.3, 0.2, 1])),
                 "contype": "1", "conaffinity": "1", "group": "0",
                 "mass": str(spec.get("mass", 0.2)),
                 "friction": " ".join(str(v) for v in spec.get("friction",
                                                               [1.0, 0.01, 0.001]))}
        # A smooth cylinder needs firmer contact than a cardboard box: with the
        # default softness the jaws closed 6 mm per side INTO a 73 mm bottle and
        # it squirted out, so the robot dragged it along the table instead of
        # lifting it. These are the same values the gripper pads use.
        if "solref" in spec:
            attrs["solref"] = " ".join(str(v) for v in spec["solref"])
        if "solimp" in spec:
            attrs["solimp"] = " ".join(str(v) for v in spec["solimp"])
        if spec["type"] == "box":
            attrs["size"] = " ".join(str(v / 2.0) for v in spec["size"])
        elif spec["type"] == "sphere":
            attrs["size"] = str(spec["radius"])
        elif spec["type"] == "cylinder":
            attrs["size"] = f"{spec['radius']} {spec['length'] / 2.0}"
        ET.SubElement(body, "geom", attrs)

    # Markers: visual only, no collision. Goal regions, keep-out indicators.
    for spec in scene.get("markers", []):
        body = ET.SubElement(world, "body", {
            "name": spec["name"],
            "pos": " ".join(str(v) for v in spec["pos"]),
        })
        attrs = {"name": spec["name"], "type": spec.get("type", "sphere"),
                 "rgba": " ".join(str(v) for v in spec.get("rgba", [0.2, 0.6, 0.3, 0.5])),
                 "contype": "0", "conaffinity": "0", "group": "0"}
        if attrs["type"] == "box":
            attrs["size"] = " ".join(str(v / 2.0) for v in spec["size"])
        else:
            attrs["size"] = str(spec.get("radius", 0.03))
        ET.SubElement(body, "geom", attrs)

    for spec in scene.get("obstacles", []):
        # Geometry already present in the base MJCF (pedestal, bench). It is
        # declared in the scene file so the PLANNER sees it; re-injecting it
        # here would duplicate the body name and fail to load.
        if spec.get("in_base"):
            continue
        body = ET.SubElement(world, "body", {
            "name": spec["name"],
            "pos": " ".join(str(v) for v in spec["pos"]),
        })
        attrs = {
            "name": spec["name"],
            "type": spec["type"],
            "rgba": " ".join(str(v) for v in spec.get("rgba", [0.6, 0.6, 0.6, 1])),
            "contype": "1",
            "conaffinity": "1",
            # group 0 = visible AND collidable. The menagerie convention puts
            # collision-only geometry in group 3, which default renderers hide
            # — obstacles written that way are physically present but invisible
            # in every screenshot, which is a confusing way to debug a planner.
            "group": "0",
        }
        if spec["type"] == "box":
            half = [v / 2.0 for v in spec["size"]]
            attrs["size"] = " ".join(str(v) for v in half)
        elif spec["type"] == "sphere":
            attrs["size"] = str(spec["radius"])
        elif spec["type"] == "cylinder":
            attrs["size"] = f"{spec['radius']} {spec['length'] / 2.0}"
        else:
            raise ValueError(f"unsupported type {spec['type']!r}")
        ET.SubElement(body, "geom", attrs)

    ET.indent(tree, space="  ")
    tree.write(out, encoding="unicode")
    print(f"wrote {out.relative_to(ROOT)}  "
          f"({sum(1 for o in scene.get('obstacles', []) if not o.get('in_base'))} added, "
          f"{sum(1 for o in scene.get('obstacles', []) if o.get('in_base'))} already in base, "
          f"{len(scene.get('props', []))} props, "
          f"{len(scene.get('markers', []))} markers)")

    import mujoco
    m = mujoco.MjModel.from_xml_path(str(out))
    print(f"loads in MuJoCo: {m.ngeom} geoms, {m.nbody} bodies")


if __name__ == "__main__":
    main()
