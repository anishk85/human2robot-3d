"""
Nonlinear Model Predictive Control for the arm.

At every control step, solve

    min    sum_{k=0}^{N-1} [ ||q_k - q_ref_k||^2_Q + ||dq_k - dq_ref_k||^2_Qd
    U,X                      + ||tau_k||^2_R + ||tau_k - tau_{k-1}||^2_Rd ]
           + ||q_N - q_ref_N||^2_P + ||dq_N - dq_ref_N||^2_Pd

    s.t.   x_0        = x_measured                      (where we actually are)
           x_{k+1}    = f(x_k, tau_k)                   (rigid-body dynamics)
           q_min     <= q_k  <= q_max                   (joint limits)
           |dq_k|    <= dq_max                          (velocity limits)
           |tau_k|   <= tau_max                         (ACTUATOR limits)

apply tau_0, discard the rest, move one step, repeat.

WHAT THIS BUYS OVER COMPUTED TORQUE, CONCRETELY
Computed torque computes a torque and then clips it. The clip is invisible to
the control law: the cancellation silently stops holding and tracking collapses
(we measured 53x degradation at 0.10 s). MPC has tau_max as a CONSTRAINT, so it
plans a trajectory the actuators can actually produce — it slows down ahead of
time rather than discovering the limit on arrival. That is the honest headline
claim, and the one T2 in the benchmark is designed to test.

DESIGN CHOICES

state = (q, dq), not q
    The dynamics are second order. A predictor that knows only position cannot
    tell a stationary arm from one flying through the same point.

multiple shooting, not single shooting
    Single shooting makes x_N a deeply nested composition of f, so the
    Jacobian is dense and badly conditioned over long horizons. Multiple
    shooting keeps every x_k as a decision variable with its own defect
    constraint: more variables, but sparse, well-conditioned, and much easier
    to warm-start.

RK4, not Euler
    At dt = 50 ms Euler drifts enough that the optimiser exploits the
    integration error — it finds "free" energy that the real plant will not
    provide. RK4 costs four dynamics evaluations and removes the artefact.

warm start
    Consecutive problems differ only by one time step. Shifting the previous
    solution forward typically cuts iterations by an order of magnitude; it is
    the single most important thing for making this run fast.

REAL-TIME: WHERE THIS IMPLEMENTATION STANDS, HONESTLY
Measured on a 20-node horizon, UR5e, CasADi + IPOPT, this machine:

    max_iter    mean ms    Hz     EE RMSE
       1         109       7.8    1.54e-03
       2         184       4.8    1.54e-03
       4         288       2.8    1.54e-03
      60         285       2.9    1.54e-03

Two things follow.

First, TRACKING DOES NOT IMPROVE WITH CONVERGENCE. One iteration gives exactly
the same closed-loop error as sixty. This is the Real-Time Iteration principle
(Diehl et al.): the solution is a prediction, the plant is re-measured next
step anyway, and feedback corrects what the truncated solve missed. Solving to
optimality each step is wasted work.

But that holds only while no constraint is ACTIVE. On the obstacle task,
where the solution sits exactly on the boundary:

    max_iter    min distance to obstacle   (radius 0.130 m)
       4            0.114   VIOLATES
      15            0.130   on the constraint
      40            0.130   on the constraint

A truncated solve tracks fine and violates constraints. Feedback corrects a
suboptimal input next step; it does not undo a collision. So: few iterations
for tracking, converge when a constraint is active.

Second, WE ARE NOT REAL-TIME. 7.8 Hz at best, against the 100 Hz the control
loop wants. The cost is not optimisation — it is evaluating derivatives of a
~150k-node expression graph from Python. Getting to 100 Hz needs generated,
condensed C code: that is what acados does, and it is the next step, not a
claim we can make now. Any result produced at this rate is a simulation study,
not a demonstration of real-time control, and should be reported as such.
"""
from dataclasses import dataclass, field

import casadi as ca
import numpy as np
import pinocchio as pin
from pinocchio import casadi as cpin

from src.robot_model import ArmModel


@dataclass
class MPCConfig:
    horizon: int = 20              # N nodes
    dt: float = 0.02               # s per node -> N*dt seconds of preview
    # Weights were tuned, not guessed. Measured on T1 (2.5 s quintic, exact
    # model), holding everything else fixed:
    #     w_q=100,  dt=0.05  ->  1.61e-03 m
    #     w_q=100,  dt=0.02  ->  1.93e-03 m
    #     w_q=1000, dt=0.02  ->  2.43e-04 m      <- 6.6x better
    # The first comparison we ran used w_q=100 and made MPC look far worse
    # than it is. An under-tuned baseline is as misleading as a rigged one.
    w_q: float = 1000.0            # stage weight on position error
    w_dq: float = 1.0              # stage weight on velocity error
    w_tau: float = 1e-3            # control effort
    w_dtau: float = 1e-3           # control-rate penalty (smoothness)
    w_qN: float = 5000.0           # terminal position weight
    w_dqN: float = 10.0            # terminal velocity weight
    max_iter: int = 20       # see the note above: 4 tracks fine but
                             # violates active constraints
    use_limits: bool = True        # turn OFF to show what constraints are worth
    verbose: bool = False
    # Cartesian obstacles: keep the end-effector outside each sphere.
    #   obstacle  = (centre_xyz, radius)              one sphere
    #   obstacles = [(centre_xyz, radius), ...]       several
    # Spheres rather than boxes because a box's signed distance is
    # non-smooth at edges and corners, and an interior-point solver WILL
    # probe exactly there. A wall is built from a column of spheres.
    # This is a NONLINEAR, NON-CONVEX inequality on q at every node. It is the
    # canonical demonstration of what MPC can express that a feedback law
    # cannot: "do not enter this region, ever, over the next 0.4 s".
    obstacle: tuple | None = None
    obstacles: list | None = None
    # Offset-free MPC: estimate a constant joint-torque disturbance online and
    # feed it into the prediction model. Without this, MPC is NOT robust to an
    # unmodelled payload — it predicts with the same wrong M, C, g that
    # computed torque uses, and degrades by the same amount. Measured on a
    # 2 kg payload: CT 1.56e-02 m, plain MPC 1.50e-02 m. A 4 % difference is
    # not robustness.
    offset_free: bool = False
    dist_gain: float = 0.08        # observer gain, 0 = frozen, 1 = no filtering
    # JIT-compile the NLP to C. The symbolic graph for a 20-node horizon is
    # ~150k nodes, and IPOPT walks it for every Jacobian and Hessian. Compiling
    # removes the interpretation overhead; it costs a few seconds once.
    jit: bool = False      # MX keeps the graph small enough that JIT is not needed


@dataclass
class MPCStats:
    solve_times: list = field(default_factory=list)
    iterations: list = field(default_factory=list)
    costs: list = field(default_factory=list)
    failures: int = 0

    def summary(self) -> dict:
        t = np.asarray(self.solve_times) * 1000.0
        return {
            "mean_ms": float(t.mean()) if len(t) else float("nan"),
            "p99_ms": float(np.percentile(t, 99)) if len(t) else float("nan"),
            "max_ms": float(t.max()) if len(t) else float("nan"),
            "mean_iters": float(np.mean(self.iterations)) if self.iterations else 0.0,
            "failures": self.failures,
            "achievable_hz": float(1000.0 / np.percentile(t, 99)) if len(t) else 0.0,
        }


class NMPC:
    """Nonlinear MPC on the full rigid-body dynamics, via CasADi + IPOPT."""

    def __init__(self, arm: ArmModel, cfg: MPCConfig | None = None,
                 tau_max=None, dq_max=None):
        self.arm = arm
        self.cfg = cfg or MPCConfig()
        nq, nv = arm.model.nq, arm.model.nv
        self.nq, self.nv, self.nx, self.nu = nq, nv, nq + nv, nv

        # Symbolic copies of the SAME model the controller believes. If the
        # plant differs, that is model mismatch — deliberately, not by accident.
        self.cmodel = cpin.Model(arm.model)
        self.cdata = self.cmodel.createData()

        self.tau_max = (np.asarray(tau_max, float) if tau_max is not None
                        else np.asarray(arm.cfg["limits"]["tau_max"], float))
        self.dq_max = (np.asarray(dq_max, float) if dq_max is not None
                       else np.asarray(arm.cfg["limits"]["dq_max"], float))
        self.q_min = np.asarray(arm.model.lowerPositionLimit, float)
        self.q_max = np.asarray(arm.model.upperPositionLimit, float)

        self._build_fk()
        self._build_dynamics()
        self._build_solver()
        self._warm = None
        self._d_hat = np.zeros(self.nu)
        self._prev = None
        self.stats = MPCStats()

    def _build_fk(self) -> None:
        """Symbolic end-effector position, for Cartesian constraints."""
        q = ca.SX.sym("q", self.nq)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, q)
        p = self.cdata.oMf[self.arm.ee_frame_id].translation
        self.fk = ca.Function("fk", [q], [p])

    # ---- dynamics --------------------------------------------------------
    def _build_dynamics(self) -> None:
        """x_dot = [dq, aba(q, dq, tau)], then one RK4 step."""
        q = ca.SX.sym("q", self.nq)
        dq = ca.SX.sym("dq", self.nv)
        tau = ca.SX.sym("tau", self.nu)
        x = ca.vertcat(q, dq)

        ddq = cpin.aba(self.cmodel, self.cdata, q, dq, tau)
        xdot = ca.vertcat(dq, ddq)
        self.f = ca.Function("f", [x, tau], [xdot])

        h = self.cfg.dt
        k1 = self.f(x, tau)
        k2 = self.f(x + h / 2 * k1, tau)
        k3 = self.f(x + h / 2 * k2, tau)
        k4 = self.f(x + h * k3, tau)
        x_next = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.F = ca.Function("F", [x, tau], [x_next])

    # ---- the NLP ---------------------------------------------------------
    def _build_solver(self) -> None:
        N, c = self.cfg.horizon, self.cfg
        nx, nu = self.nx, self.nu

        # MX, not SX, for the decision variables.
        #
        # With SX, every call to self.F is INLINED, so a 20-node horizon
        # produces a graph of ~150k nodes that IPOPT must walk for each
        # Jacobian. Measured: 255 ms per solve at only 4 iterations — the cost
        # is graph interpretation, not optimisation. (JIT-compiling that graph
        # works in principle but takes many minutes to build.)
        #
        # With MX, self.F stays a single compiled SX Function and appears as
        # ONE call node per shooting interval. The graph is ~20 nodes instead
        # of 150k, and derivatives are propagated through the function rather
        # than through its expansion.
        X = ca.MX.sym("X", nx, N + 1)
        U = ca.MX.sym("U", nu, N)
        # Parameters: current state, reference, previous torque, disturbance.
        P = ca.MX.sym("P", nx + nx * (N + 1) + nu + nu)

        x0 = P[:nx]
        ref = ca.reshape(P[nx:nx + nx * (N + 1)], nx, N + 1)
        tau_prev = P[nx + nx * (N + 1):nx + nx * (N + 1) + nu]
        d_hat = P[nx + nx * (N + 1) + nu:]

        Q = np.diag(np.concatenate([np.full(self.nq, c.w_q),
                                    np.full(self.nv, c.w_dq)]))
        QN = np.diag(np.concatenate([np.full(self.nq, c.w_qN),
                                     np.full(self.nv, c.w_dqN)]))

        cost = 0
        g = [X[:, 0] - x0]                      # initial condition
        for k in range(N):
            e = X[:, k] - ref[:, k]
            cost += ca.mtimes([e.T, ca.DM(Q), e])
            cost += c.w_tau * ca.sumsqr(U[:, k])
            du = U[:, k] - (tau_prev if k == 0 else U[:, k - 1])
            cost += c.w_dtau * ca.sumsqr(du)
            # The plant receives U; the model is told U + d_hat, so the
            # prediction accounts for the estimated mismatch.
            g.append(X[:, k + 1] - self.F(X[:, k], U[:, k] + d_hat))   # defect
        eN = X[:, N] - ref[:, N]
        cost += ca.mtimes([eN.T, ca.DM(QN), eN])

        # Obstacle constraints, one per node. Written as a squared distance so
        # the expression stays smooth at the centre (||.|| is not
        # differentiable at zero, and a solver WILL probe there).
        obs = list(c.obstacles) if c.obstacles else []
        if c.obstacle is not None:
            obs.append(c.obstacle)
        n_obs = 0
        for k in range(N + 1):
            if not obs:
                break
            p_ee = self.fk(X[:self.nq, k])
            for centre, radius in obs:
                g.append(ca.sumsqr(p_ee - ca.DM(np.asarray(centre, float)))
                         - float(radius) ** 2)
                n_obs += 1
        self.n_obs = n_obs
        self.obstacles = obs

        nlp = {
            "x": ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1)),
            "f": cost,
            "g": ca.vertcat(*g),
            "p": P,
        }
        opts = {
            "ipopt.max_iter": c.max_iter,
            "ipopt.print_level": 5 if c.verbose else 0,
            "ipopt.sb": "yes",
            "ipopt.tol": 1e-4,
            "ipopt.acceptable_tol": 1e-3,
            "ipopt.warm_start_init_point": "yes",
            "print_time": False,
        }
        if c.jit:
            opts.update({
                "jit": True,
                "jit_options": {"flags": ["-O1"], "verbose": False},
                "compiler": "shell",
            })
        self.solver = ca.nlpsol("nmpc", "ipopt", nlp, opts)

        # Bounds. Defects are equalities (= 0); obstacle rows are one-sided
        # inequalities  dist^2 - r^2 >= 0.
        self.lbg = np.concatenate([np.zeros(nx * (N + 1)), np.zeros(n_obs)])
        self.ubg = np.concatenate([np.zeros(nx * (N + 1)),
                                   np.full(n_obs, np.inf)])

        if c.use_limits:
            lbx_state = np.concatenate([self.q_min, -self.dq_max])
            ubx_state = np.concatenate([self.q_max, self.dq_max])
            lbu, ubu = -self.tau_max, self.tau_max
        else:
            big = 1e9
            lbx_state = np.full(nx, -big); ubx_state = np.full(nx, big)
            lbu = np.full(nu, -big); ubu = np.full(nu, big)

        self.lbx = np.concatenate([np.tile(lbx_state, N + 1), np.tile(lbu, N)])
        self.ubx = np.concatenate([np.tile(ubx_state, N + 1), np.tile(ubu, N)])

    # ---- solve -----------------------------------------------------------
    def reset(self) -> None:
        self._warm = None
        self.stats = MPCStats()
        self._d_hat = np.zeros(self.nu)
        self._prev = None

    def update_disturbance(self, q, dq, tau_applied, dt_meas) -> np.ndarray:
        """
        Estimate a constant joint-torque disturbance from what the plant
        actually did versus what the model said it would do.

            ddq_measured  from finite differences of dq
            ddq_model     = aba(q, dq, tau_applied + d_hat)
            d_hat        += gain * M(q) (ddq_measured - ddq_model)

        Multiplying the acceleration error by M converts it into the torque
        that would explain it — the quantity the model is missing. A
        first-order filter keeps it from chasing differentiation noise.

        This is the whole mechanism by which MPC becomes robust to an unknown
        payload. The optimiser is unchanged; it is simply told the truth.
        """
        from src import robot_model as rm_
        if not self.cfg.offset_free:
            return self._d_hat
        if self._prev is not None and dt_meas > 0:
            dq_prev, tau_prev = self._prev
            ddq_meas = (np.asarray(dq) - dq_prev) / dt_meas
            ddq_model = rm_.forward_dynamics(self.arm, q, dq_prev,
                                             tau_prev + self._d_hat)
            resid = rm_.mass_matrix(self.arm, q) @ (ddq_meas - ddq_model)
            self._d_hat = ((1 - self.cfg.dist_gain) * self._d_hat
                           + self.cfg.dist_gain * (self._d_hat + resid))
            lim = 0.8 * self.tau_max
            self._d_hat = np.clip(self._d_hat, -lim, lim)
        self._prev = (np.asarray(dq).copy(), np.asarray(tau_applied).copy())
        return self._d_hat

    def __call__(self, x_now: np.ndarray, ref: np.ndarray,
                 tau_prev: np.ndarray | None = None) -> np.ndarray:
        """
        One MPC step. `ref` is (nx, N+1): the reference states over the horizon.
        Returns tau_0 — the first control. Everything else is discarded, which
        is what makes this feedback rather than open-loop planning.
        """
        import time
        N = self.cfg.horizon
        tau_prev = np.zeros(self.nu) if tau_prev is None else np.asarray(tau_prev)
        if not hasattr(self, "_d_hat"):
            self._d_hat = np.zeros(self.nu)
        p = np.concatenate([x_now, ref.reshape(-1, order="F"), tau_prev,
                            self._d_hat])

        if self._warm is None:
            X0 = np.tile(x_now, (N + 1, 1)).T
            U0 = np.zeros((self.nu, N))
            w0 = np.concatenate([X0.reshape(-1, order="F"),
                                 U0.reshape(-1, order="F")])
        else:
            w0 = self._warm

        t0 = time.perf_counter()
        sol = self.solver(x0=w0, lbx=self.lbx, ubx=self.ubx,
                          lbg=self.lbg, ubg=self.ubg, p=p)
        dt_solve = time.perf_counter() - t0

        ok = self.solver.stats()["success"]
        if not ok:
            self.stats.failures += 1
        self.stats.solve_times.append(dt_solve)
        self.stats.iterations.append(self.solver.stats().get("iter_count", 0))
        self.stats.costs.append(float(sol["f"]))

        w = np.asarray(sol["x"]).flatten()
        nX = self.nx * (N + 1)
        U = w[nX:].reshape(self.nu, N, order="F")

        # Shift for the next call: states and controls move one node earlier,
        # the tail is repeated. This is why the next solve takes a handful of
        # iterations instead of dozens.
        X = w[:nX].reshape(self.nx, N + 1, order="F")
        Xs = np.concatenate([X[:, 1:], X[:, -1:]], axis=1)
        Us = np.concatenate([U[:, 1:], U[:, -1:]], axis=1)
        self._warm = np.concatenate([Xs.reshape(-1, order="F"),
                                     Us.reshape(-1, order="F")])
        return U[:, 0].copy()


def reference_window(traj, t: float, N: int, dt: float, nq: int) -> np.ndarray:
    """
    Sample the trajectory over the horizon, as (2*nq, N+1).

    This is MPC's structural advantage over feedback: it sees where the
    reference is GOING, not only where it is now. Beyond the end of the
    trajectory, Trajectory.at() clamps, so the horizon holds the final posture
    rather than extrapolating out of the workspace.
    """
    out = np.zeros((2 * nq, N + 1))
    for k in range(N + 1):
        q, dq, _ = traj.at(t + k * dt)
        out[:nq, k] = q
        out[nq:, k] = dq
    return out
