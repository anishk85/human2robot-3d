"""
Motion planning — choosing WHICH WAY around the obstacles.

Algorithm: RRT-Connect (Kuffner & LaValle, 2000). Two trees, one from the
start and one from the goal, each greedily reaching toward the other's newest
node until they meet.

WHY SAMPLING, NOT OPTIMISATION
The free configuration space of a 6-DoF arm among obstacles is non-convex and
can be disconnected into homotopy classes — "left of the pillar" and "right of
the pillar" are separated by a barrier of infeasible configurations. A
gradient method cannot cross that barrier: it will refine whichever class it
started in, forever. Sampling can, because it does not follow gradients at all.
That is the single reason this file exists and MPC cannot replace it.

WHY BIDIRECTIONAL
A single tree from the start wastes most of its samples exploring regions that
lead nowhere. Growing from both ends and meeting in the middle is typically an
order of magnitude faster, because the goal tree biases the search toward the
goal without the greediness that makes goal-biased single-tree RRT get stuck
behind obstacles.

WHAT THIS DOES NOT DO
No time, no velocity, no torque, no dynamics. It returns a sequence of
collision-free configurations — a PATH, P(s). Putting time on it is
trajectory.reparameterize()'s job, and that step can make a geometrically
valid path dynamically infeasible.
"""
from dataclasses import dataclass, field

import numpy as np
import pinocchio as pin

from src.collision import CollisionModel

_TRAPPED, _ADVANCED, _REACHED = 0, 1, 2


@dataclass
class PlanResult:
    path: np.ndarray | None          # (N, nq) waypoints, or None on failure
    success: bool
    iterations: int
    n_nodes: int
    collision_checks: int
    time_s: float
    message: str = ""
    raw_path: np.ndarray | None = None   # before smoothing


class _Tree:
    """Nodes plus parent indices. Linear nearest-neighbour: with a few
    thousand nodes in 6-D, a KD-tree's rebuild cost is not worth it."""

    def __init__(self, root: np.ndarray):
        self.nodes = [np.asarray(root, float)]
        self.parent = [-1]

    def add(self, q: np.ndarray, parent: int) -> int:
        self.nodes.append(np.asarray(q, float))
        self.parent.append(parent)
        return len(self.nodes) - 1

    def nearest(self, q: np.ndarray) -> int:
        d = np.linalg.norm(np.asarray(self.nodes) - q, axis=1)
        return int(np.argmin(d))

    def branch(self, idx: int) -> list[np.ndarray]:
        out = []
        while idx != -1:
            out.append(self.nodes[idx])
            idx = self.parent[idx]
        return out[::-1]


class RRTConnect:
    def __init__(
        self,
        cm: CollisionModel,
        step: float = 0.25,          # rad, extension length
        edge_res: float = 0.02,      # rad, edge-check resolution (see below)
        max_iter: int = 4000,
        seed: int = 0,
    ):
        # CHOOSING edge_res.
        # Edge checking samples the straight line in configuration space, so a
        # thin obstacle can slip between two samples. The bound that matters is
        # Cartesian: for the UR5e the end-effector moves at most ~0.85 m per
        # radian of a single joint (full reach, worst case). The thinnest thing
        # in our scene is the 0.04 m table slab, so to be sure of hitting it:
        #
        #     res < 0.04 / 0.85 ~= 0.047 rad
        #
        # 0.05 was over that bound and did tunnel: with edge_res=0.05 one seed
        # in six produced a path that failed verification at finer resolution.
        # 0.02 gives a ~2x safety factor. This is a real cost — edge checks
        # dominate planning time — but a path that is "collision-free" only at
        # the resolution that built it is not collision-free.
        self.cm = cm
        self.arm = cm.arm
        self.step = step
        self.edge_res = edge_res
        self.max_iter = max_iter
        self.rng = np.random.default_rng(seed)
        self.lo = np.maximum(self.arm.model.lowerPositionLimit, -np.pi)
        self.hi = np.minimum(self.arm.model.upperPositionLimit, np.pi)
        self._checks = 0

    # ---- primitives ------------------------------------------------------
    def _sample(self) -> np.ndarray:
        return self.rng.uniform(self.lo, self.hi)

    def _free(self, q) -> bool:
        self._checks += 1
        return self.cm.is_free(q)

    def _edge_free(self, a, b) -> bool:
        self._checks += 1
        return self.cm.edge_is_free(a, b, self.edge_res)

    def _steer(self, frm: np.ndarray, to: np.ndarray) -> np.ndarray:
        """Move from `frm` toward `to`, at most `step`."""
        d = to - frm
        n = float(np.linalg.norm(d))
        if n <= self.step:
            return to.copy()
        return frm + d * (self.step / n)

    def _extend(self, tree: _Tree, q_target: np.ndarray):
        """One step of the tree toward q_target."""
        i_near = tree.nearest(q_target)
        q_near = tree.nodes[i_near]
        q_new = self._steer(q_near, q_target)
        if not self._free(q_new) or not self._edge_free(q_near, q_new):
            return _TRAPPED, None
        idx = tree.add(q_new, i_near)
        reached = np.allclose(q_new, q_target, atol=1e-9)
        return (_REACHED if reached else _ADVANCED), idx

    def _connect(self, tree: _Tree, q_target: np.ndarray):
        """Keep extending until blocked or arrived — the 'Connect' heuristic."""
        status, idx = _ADVANCED, None
        while status == _ADVANCED:
            status, new_idx = self._extend(tree, q_target)
            if new_idx is not None:
                idx = new_idx
        return status, idx

    # ---- planning --------------------------------------------------------
    def plan(self, q_start, q_goal, smooth: bool = True) -> PlanResult:
        import time
        t0 = time.perf_counter()
        self._checks = 0
        q_start = np.asarray(q_start, float)
        q_goal = np.asarray(q_goal, float)

        # Fail fast and say WHY. A planner that returns "no path" when the
        # goal itself is inside an obstacle wastes the caller's afternoon.
        if not self._free(q_start):
            return PlanResult(None, False, 0, 0, self._checks,
                              time.perf_counter() - t0, "start is in collision")
        if not self._free(q_goal):
            return PlanResult(None, False, 0, 0, self._checks,
                              time.perf_counter() - t0, "goal is in collision")

        # The straight line often works; trying it first costs one edge check.
        if self._edge_free(q_start, q_goal):
            path = np.array([q_start, q_goal])
            return PlanResult(path, True, 0, 2, self._checks,
                              time.perf_counter() - t0,
                              "straight line was free", path)

        ta, tb = _Tree(q_start), _Tree(q_goal)
        a_is_start = True

        for it in range(self.max_iter):
            q_rand = self._sample()
            status, idx_a = self._extend(ta, q_rand)
            if status != _TRAPPED:
                status_b, idx_b = self._connect(tb, ta.nodes[idx_a])
                if status_b == _REACHED:
                    branch_a = ta.branch(idx_a)
                    branch_b = tb.branch(idx_b)
                    if a_is_start:
                        raw = branch_a + branch_b[::-1][1:]
                    else:
                        raw = branch_b + branch_a[::-1][1:]
                    raw = np.array(raw)
                    path = self.shortcut(raw) if smooth else raw
                    return PlanResult(
                        path, True, it + 1,
                        len(ta.nodes) + len(tb.nodes), self._checks,
                        time.perf_counter() - t0, "connected", raw)
            # Swap, so both trees grow evenly.
            ta, tb = tb, ta
            a_is_start = not a_is_start

        return PlanResult(None, False, self.max_iter,
                          len(ta.nodes) + len(tb.nodes), self._checks,
                          time.perf_counter() - t0, "max_iter reached")

    # ---- smoothing -------------------------------------------------------
    def shortcut(self, path: np.ndarray, iters: int = 200) -> np.ndarray:
        """
        Randomised shortcutting: repeatedly try to replace a sub-path with the
        straight line between its endpoints.

        RRT output is jagged because it is built from random extensions — it is
        collision-free but nobody would call it good. Shortcutting is cheap,
        and critically it CANNOT change homotopy class: every replacement is
        checked for collisions, so it can only straighten within the route the
        planner already chose. The expensive global decision is preserved.
        """
        path = [np.asarray(p, float) for p in path]
        for _ in range(iters):
            if len(path) <= 2:
                break
            i = self.rng.integers(0, len(path) - 2)
            j = self.rng.integers(i + 2, len(path))
            if self._edge_free(path[i], path[j]):
                path = path[:i + 1] + path[j:]
        return np.array(path)

    def blend_corners(self, path: np.ndarray, radius: float = 0.30,
                      n_blend: int = 12, shrink: float = 0.5,
                      tries: int = 6) -> np.ndarray:
        """
        Round the corners of a polyline, keeping it collision-free.

        WHY THIS IS NEEDED
        A shortcut path is a polyline: collision-free, but with sharp corners.
        Acceleration along a path goes as (curvature) x (speed)^2, and a corner
        has unbounded curvature — so ANY timing law demands unbounded torque
        there. Measured on our 5-waypoint plan: 226 N.m at a leisurely 6 s
        traversal, against a 150 N.m limit.

        Fitting a smooth spline through the sparse waypoints instead is worse:
        it bulges up to 29 degrees off the planned path and lands in the pillar.

        So: cut each corner by `radius` along both adjacent segments and insert
        a quadratic Bezier. Then CHECK IT. If a blend collides, shrink its
        radius and retry — the corner is near an obstacle and must stay tight.
        Collision-freedom is never traded for smoothness; the blend is just
        reduced until it fits.
        """
        P = [np.asarray(p, float) for p in path]
        if len(P) < 3:
            return np.array(P)

        out = [P[0]]
        for i in range(1, len(P) - 1):
            a, b, c = P[i - 1], P[i], P[i + 1]
            r = radius
            for _ in range(tries):
                la = float(np.linalg.norm(b - a))
                lc = float(np.linalg.norm(c - b))
                t = min(r, 0.45 * la, 0.45 * lc)
                if t <= 1e-6:
                    break
                p0 = b + (a - b) * (t / la)
                p2 = b + (c - b) * (t / lc)
                u = np.linspace(0.0, 1.0, n_blend)[:, None]
                arc = (1 - u) ** 2 * p0 + 2 * (1 - u) * u * b + u ** 2 * p2
                ok = all(self.cm.is_free(q) for q in arc)
                if ok and self._edge_free(out[-1], arc[0]):
                    out.extend(arc)
                    break
                r *= shrink
            else:
                out.append(b)
                continue
            if r * shrink ** (tries - 1) > radius:   # unreachable, keeps lint quiet
                out.append(b)
        out.append(P[-1])
        return np.array(out)

    # ---- diagnostics -----------------------------------------------------
    def path_length(self, path: np.ndarray) -> float:
        return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))

    def verify(self, path: np.ndarray, res: float | None = None) -> dict:
        """Independent re-check of a finished path, at finer resolution."""
        res = res or self.edge_res / 4
        bad = [k for k in range(len(path) - 1)
               if not self.cm.edge_is_free(path[k], path[k + 1], res)]
        clearances = [self.cm.clearance(q) for q in path]
        return {
            "all_edges_free": len(bad) == 0,
            "bad_edges": bad,
            "min_clearance": float(min(clearances)),
            "waypoints": len(path),
            "length_rad": self.path_length(path),
        }
