"""The retry half of the loop: given an imperfect tracker, does correcting and retrying converge?

Split the tracker's error on a state x into a reproducible part and an independent part,

    e(x) = b(x) + n,     b reproducible,  n ~ N(0, sigma_n)

and write f for the shared fraction that `shared_bias.py` measures on real data. Since the two
parts are independent, f = sigma_b^2 / (sigma_b^2 + sigma_n^2): f is exactly the share of the
error variance that is reproducible.

The loop observes the human demo once, A = x* + b(x*) + n_A, then repeatedly executes a command u,
observes the result B = u + b(u) + n_t, and corrects u by k(A - B). It drives the *observed*
result onto the *observed* demo, so at convergence u sits where b(u) + n_t equals b(x*) + n_A. If
b is the same function on both videos, it cancels, and what is left is the difference of two noise
draws. That gives the whole thing in closed form:

    open loop    sqrt(sigma_b^2 + sigma_n^2)        = sigma
    closed loop  sigma_n * sqrt(2 / (2 - k))        = sigma * sqrt(2(1-f) / (2-k))

so with unit gain the loop helps precisely when f > 1/2, improving by 1/sqrt(2(1-f)), and a lower
gain over more retries buys back up to another factor of sqrt(2) by averaging the noise down. Two
to five retries, as the diagram says, puts a hard floor under how low the gain can go.

Two things the closed form assumes and the simulation does not: that b is smooth enough to be the
same at u as at x*, and that the robot's own actuation is exact. Both are swept.
"""
from __future__ import annotations

import argparse

import numpy as np


def bias_field(rng: np.random.Generator, dim: int, scale: float, length: float):
    """A smooth reproducible error field: a few random Fourier modes, so nearby states share bias.

    The length scale matters because the human's state and the robot's state are never identical.
    The loop only cancels bias to the extent that b(u) is still b(x*) at the distance between them.
    """
    n_modes = 24
    W = rng.normal(0, 1.0 / max(length, 1e-6), (n_modes, dim))
    phi = rng.uniform(0, 2 * np.pi, n_modes)
    A = rng.normal(0, 1, (n_modes, dim))

    def b(x):
        return (np.cos(x @ W.T + phi) @ A) * scale / np.sqrt(n_modes / 2)
    return b


def run(f: float, sigma: float, k: float, retries: int, length: float, act: float,
        dim: int = 6, trials: int = 4000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    s_b = sigma * np.sqrt(f)
    s_n = sigma * np.sqrt(1 - f)

    open_loop, closed = [], []
    per_retry = np.zeros(retries + 1)
    for t in range(trials):
        b = bias_field(rng, dim, s_b, length)
        x = rng.normal(0, 1.0, dim)                      # the state the human demonstrated
        A = x + b(x) + rng.normal(0, s_n, dim)           # observed once, errors baked in

        u = A.copy()                                     # open loop: just execute what was seen
        y = u + rng.normal(0, act, dim)
        open_loop.append(np.linalg.norm(y - x))
        per_retry[0] += np.linalg.norm(y - x)

        for r in range(retries):
            B = y + b(y) + rng.normal(0, s_n, dim)       # same tracker, same bias field
            u = u + k * (A - B)
            y = u + rng.normal(0, act, dim)
            per_retry[r + 1] += np.linalg.norm(y - x)
        closed.append(np.linalg.norm(y - x))
    return dict(open=float(np.mean(open_loop)), closed=float(np.mean(closed)),
                curve=per_retry / trials)


def main(sigma: float, retries: int, length: float, act: float) -> None:
    print(f"error std {sigma:.2f} units, {retries} retries, bias length scale {length:.1f}, "
          f"actuation noise {act:.2f}\n")
    print("How the loop does as the error goes from pure noise to pure reproducible bias.")
    print("'predicted' is sigma*sqrt(2(1-f)/(2-k)), which ignores the length scale "
          "and actuation.\n")
    print(f"{'shared f':>9} {'gain k':>7} {'open':>8} {'closed':>8} {'gain':>8} {'predicted':>10}")
    print("-" * 56)
    for f in (0.0, 0.25, 0.5, 0.7, 0.85, 0.95, 0.99):
        for k in (1.0, 0.6):
            r = run(f, sigma, k, retries, length, act)
            pred = sigma * np.sqrt(2 * (1 - f) / (2 - k))
            print(f"{f:9.2f} {k:7.1f} {r['open']:8.3f} {r['closed']:8.3f} "
                  f"{r['open']/r['closed']:7.2f}x {pred:10.3f}")
        print()

    print("Break-even is f = 0.5 at unit gain: below it the loop is subtracting two independent")
    print("errors and lands sqrt(2) worse than doing nothing.\n")

    print("Retry count, at f = 0.85:")
    for k in (1.0, 0.6, 0.35):
        c = run(0.85, sigma, k, 6, length, act)["curve"]
        print(f"  k={k:.2f}  " + "  ".join(f"{v:.3f}" for v in c))
    print("  (column 0 is open loop, then one column per retry)\n")

    print("Sensitivity to how far the robot's state drifts from the human's, at f = 0.85, k = 1:")
    print(f"{'bias length':>12} {'open':>8} {'closed':>8} {'gain':>8}")
    for L in (10.0, 3.0, 1.0, 0.5, 0.25):
        r = run(0.85, sigma, 1.0, retries, L, act)
        print(f"{L:12.2f} {r['open']:8.3f} {r['closed']:8.3f} {r['open']/r['closed']:7.2f}x")
    print("  (short length scale = the bias field varies faster than the gap the loop closes,")
    print("   so b(u) is no longer b(x*) and the cancellation stops working)")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--sigma", type=float, default=1.0)
    a.add_argument("--retries", type=int, default=4)
    a.add_argument("--length", type=float, default=3.0)
    a.add_argument("--act", type=float, default=0.05)
    args = a.parse_args()
    main(args.sigma, args.retries, args.length, args.act)
