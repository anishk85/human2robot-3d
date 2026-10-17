"""
Collision checking — the single question a motion planner asks, thousands of
times per second:

    is this configuration q collision-free?

Engine: Coal (formerly HPP-FCL), via Pinocchio's geometry model. NOT MuJoCo.

WHY NOT MuJoCo
MuJoCo answers "what contact forces arise", which requires stepping physics.
The planner needs a purely geometric predicate, and needs it ~10^4 times per
query. Coal gives exact distance queries on the same geometry with no physics,
and short-circuits on the first collision found.

MuJoCo stays as the INDEPENDENT validator: after planning, we replay the path
through it and confirm it agrees. Two engines, two jobs — the same split as
model vs plant.

SAFETY ASYMMETRY
A false negative (we say free, reality collides) is a crash.
A false positive (we say blocked, actually free) costs efficiency.
So the planner's geometry is inflated by `safety_margin`. Never deflated.
"""
from dataclasses import dataclass, field
from pathlib import Path

try:
    import coal
except ImportError:  # pinocchio <3 ships the same library under its old name
    import hppfcl as coal   # Box / Sphere / Cylinder / CollisionGeometry are identical
import numpy as np
import pinocchio as pin
import yaml

from src.robot_model import ArmModel, ROOT


@dataclass
class CollisionModel:
    arm: ArmModel
    geom_model: pin.GeometryModel
    geom_data: pin.GeometryData
    scene: dict = field(default_factory=dict)
    n_robot_geoms: int = 0

    # ---- the planner's predicate ----------------------------------------
    def is_free(self, q: np.ndarray, stop_at_first: bool = True) -> bool:
        """True if q is collision-free. This is the hot path."""
        return not pin.computeCollisions(
            self.arm.model, self.arm.data, self.geom_model, self.geom_data,
            np.asarray(q, float), stop_at_first,
        )

    def clearance(self, q: np.ndarray) -> float:
        """
        Minimum distance between any active pair, in metres.
        Negative means penetration. Costlier than is_free — use it for
        diagnostics, cost shaping, and safety reporting, not inside the
        planner's inner loop.
        """
        pin.computeDistances(self.arm.model, self.arm.data, self.geom_model,
                             self.geom_data, np.asarray(q, float))
        return float(min(r.min_distance for r in self.geom_data.distanceResults))

    def colliding_pairs(self, q: np.ndarray) -> list[tuple[str, str]]:
        """Which objects are touching. For debugging a 'why is this blocked'."""
        pin.computeCollisions(self.arm.model, self.arm.data, self.geom_model,
                              self.geom_data, np.asarray(q, float), False)
        out = []
        for k, res in enumerate(self.geom_data.collisionResults):
            if res.isCollision():
                pair = self.geom_model.collisionPairs[k]
                out.append((self.geom_model.geometryObjects[pair.first].name,
                            self.geom_model.geometryObjects[pair.second].name))
        return out

    # ---- edge checking ---------------------------------------------------
    def edge_is_free(self, q0, q1, resolution: float = 0.05) -> bool:
        """
        Is the straight line in configuration space from q0 to q1 free?

        Discretised, so it can miss a thin obstacle between samples. That is
        the standard compromise: exact continuous checking needs swept-volume
        queries that cost far more than simply sampling finely. `resolution`
        is in radians of the largest joint motion — pick it smaller than the
        thinnest obstacle you care about.

        Checked in a bisecting order rather than left to right: most
        collisions on a bad edge are near the middle, so this rejects bad
        edges sooner on average.
        """
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        d = float(np.abs(pin.difference(self.arm.model, q0, q1)).max())
        n = max(int(np.ceil(d / resolution)), 1)
        if not (self.is_free(q0) and self.is_free(q1)):
            return False
        # bisecting sweep
        order, stack = [], [(0, n)]
        while stack:
            a, b = stack.pop()
            if b - a <= 1:
                continue
            m = (a + b) // 2
            order.append(m)
            stack.append((a, m)); stack.append((m, b))
        for i in order:
            qi = pin.interpolate(self.arm.model, q0, q1, i / n)
            if not self.is_free(qi):
                return False
        return True


def _coal_shape(spec: dict, margin: float) -> coal.CollisionGeometry:
    kind = spec["type"]
    if kind == "box":
        h = np.asarray(spec["size"], float) / 2.0 + margin
        return coal.Box(*h * 2.0)
    if kind == "sphere":
        return coal.Sphere(float(spec["radius"]) + margin)
    if kind == "cylinder":
        return coal.Cylinder(float(spec["radius"]) + margin,
                             float(spec["length"]) + 2 * margin)
    raise ValueError(f"unsupported obstacle type {kind!r}")


def load(arm: ArmModel, scene_name: str | None = "table",
         self_collision: bool = True) -> CollisionModel:
    """
    Build the planner's collision model: robot geometry + scene obstacles.

    Robot geometry comes from the same model file both engines read, so the
    nine collision objects here are exactly MuJoCo's nine contype=1 geoms.
    """
    model_path = str(ROOT / arm.cfg["model"])
    gm = pin.buildGeomFromMJCF(arm.model, model_path, pin.GeometryType.COLLISION)
    n_robot = len(gm.geometryObjects)

    scene = {}
    if scene_name:
        scene = yaml.safe_load(
            (ROOT / "config" / "scenes" / f"{scene_name}.yaml").read_text())
        margin = float(scene.get("safety_margin", 0.0))

        # Ground. MuJoCo has an infinite plane; Coal gets a large thick slab,
        # which is equivalent for anything inside the arm's reach and avoids
        # half-space sign conventions. Without this the planner cheerfully
        # routes the elbow through the floor.
        g = scene.get("ground")
        if g is not None:
            ext = float(g.get("extent", 4.0))
            thick = 0.20
            z = float(g.get("z", 0.0))
            slab = pin.GeometryObject(
                "ground", 0, 0,
                # +margin, not -margin: inflating a floor means raising its
                # top surface. Subtracting pushes the planner's floor BELOW
                # the real one, which is the unsafe direction — it let the
                # arm's links sink ~20 mm into the ground undetected.
                pin.SE3(np.eye(3), np.array([0.0, 0.0, z - thick / 2.0 + margin])),
                coal.Box(ext, ext, thick),
            )
            slab.meshColor = np.array([0.8, 0.8, 0.82, 1.0])
            gm.addGeometryObject(slab)

        # NOTE: only `obstacles` are loaded. `props` (movable objects) and
        # `markers` (visual) are deliberately excluded: the arm is supposed to
        # reach them, and treating a pick target as an obstacle makes every
        # manipulation task infeasible by construction.
        for spec in scene.get("obstacles", []):
            placement = pin.SE3(
                pin.Quaternion(*spec.get("quat", [1.0, 0.0, 0.0, 0.0])).matrix()
                if "quat" in spec else np.eye(3),
                np.asarray(spec["pos"], float),
            )
            obj = pin.GeometryObject(spec["name"], 0, 0, placement,
                                     _coal_shape(spec, margin))
            obj.meshColor = np.asarray(spec.get("rgba", [0.6, 0.6, 0.6, 1.0]), float)
            gm.addGeometryObject(obj)

    # robot x obstacle pairs.
    # The shoulder link is BOLTED to the ground, so pairing it against the
    # ground slab reports permanent collision and blocks every configuration.
    # Real SRDF files encode exactly these exceptions; without one we disable
    # the base-to-ground pair explicitly.
    # Geometry the arm is MOUNTED on: the ground, plus anything the scene
    # marks `attached_to_base`. The shoulder link is bolted to its pedestal,
    # so pairing them reports permanent collision and blocks every
    # configuration — the planner called home blocked while MuJoCo saw zero
    # contacts. Real SRDF files encode exactly these exceptions.
    mounted_names = {"ground"}
    for spec in scene.get("obstacles", []):
        if spec.get("attached_to_base"):
            mounted_names.add(spec["name"])
    ground_idx = {j for j, o in enumerate(gm.geometryObjects)
                  if o.name in mounted_names}
    mounted = {i for i in range(n_robot)
               if int(gm.geometryObjects[i].parentJoint) <= 1}
    for i in range(n_robot):
        for j in range(n_robot, len(gm.geometryObjects)):
            if j in ground_idx and i in mounted:
                continue
            gm.addCollisionPair(pin.CollisionPair(i, j))

    if self_collision:
        # Adjacent links always touch by construction; pairing them would
        # report permanent collision. srdf files exist to encode this; without
        # one we exclude links sharing a joint or on consecutive joints.
        for i in range(n_robot):
            for j in range(i + 1, n_robot):
                ji = gm.geometryObjects[i].parentJoint
                jj = gm.geometryObjects[j].parentJoint
                if abs(int(ji) - int(jj)) <= 1:
                    continue
                gm.addCollisionPair(pin.CollisionPair(i, j))

    gd = gm.createData()
    return CollisionModel(arm, gm, gd, scene, n_robot)
