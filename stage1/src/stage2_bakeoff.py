"""Race the stage-2 representations against each other on HO-Cap.

`design_space.md` lists six candidate representations and recommends racing rather than picking.
This is the race. Every candidate gets the same policy capacity, the same optimiser, the same
number of epochs and the same action space, so the only thing varying is what the policy is shown.

The action is the TCP's motion over a short horizon, expressed in the current TCP frame: a
translation, a rotation as a 6D vector, and the change in aperture. Expressing it in the TCP frame
rather than the camera frame is what makes it an embodiment-transferable action at all, since a
robot reproducing the demonstration knows its own gripper frame but not the human's camera.

Two controls decide whether any of the numbers mean anything.

The first is a constant predictor that ignores the observation and outputs the training-set mean
action. Manipulation trajectories are smooth and heavily autocorrelated, so a policy can score well
while having learned nothing; any candidate that does not clearly beat this is not using its input.

The second is leave-one-sequence-out evaluation. Neighbouring frames within a demonstration are
near-duplicates, so a random frame split lets a policy memorise the very trajectory it is scored
on, and every candidate then looks excellent for the wrong reason.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HAND_ID = 5
HORIZON = 5
RADIUS = 0.18
NPTS = 512
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- action


def six_d(R: np.ndarray) -> np.ndarray:
    return R[:, :2].T.reshape(-1)


def action_of(a: dict, b: dict) -> np.ndarray:
    """Motion from frame a to frame b, in a's TCP frame."""
    R, p = a["tcp_R"].astype(np.float64), a["tcp_p"].astype(np.float64)
    dp = R.T @ (b["tcp_p"].astype(np.float64) - p)
    dR = R.T @ b["tcp_R"].astype(np.float64)
    return np.concatenate([dp, six_d(dR), [b["ap"] - a["ap"]]]).astype(np.float32)


# ---------------------------------------------------------------- adapters


def _local_cloud(f: dict, drop_hand: bool, add_gripper: bool, rng) -> np.ndarray:
    R, p = f["tcp_R"].astype(np.float64), f["tcp_p"].astype(np.float64)
    q = (f["pts"].astype(np.float64) - p) @ R
    keep = np.linalg.norm(q, axis=1) < RADIUS
    lbl = f["lbl"]
    if drop_hand:
        keep &= (lbl != HAND_ID)
    q, lb = q[keep], lbl[keep]
    if add_gripper:
        # a parallel-jaw gripper's own surface, which in the TCP frame is the same every time
        g = []
        for sx in (-1, 1):
            jaw = rng.uniform([-0.004, sx * f["ap"] * 0.04 - 0.004, -0.02],
                              [0.004, sx * f["ap"] * 0.04 + 0.004, 0.02], (40, 3))
            g.append(jaw)
        q = np.vstack([q] + g)
    if len(q) == 0:
        return np.zeros((NPTS, 3), np.float32)
    sel = rng.choice(len(q), NPTS, replace=len(q) < NPTS)
    return q[sel].astype(np.float32)


def _object_vec(f: dict) -> np.ndarray:
    """Object poses relative to the TCP: candidate B's embodiment-free observation."""
    R, p = f["tcp_R"].astype(np.float64), f["tcp_p"].astype(np.float64)
    out = []
    for T in f["obj_poses"][:4]:
        T = np.asarray(T, np.float64)
        if not np.isfinite(T).all():
            out.append(np.zeros(10, np.float64))
            continue
        rel_p = R.T @ (T[:3, 3] - p)
        rel_R = R.T @ T[:3, :3]
        out.append(np.concatenate([rel_p, six_d(rel_R), [1.0]]))
    return np.concatenate(out).astype(np.float32)


def _contact_graph(f: dict) -> np.ndarray:
    """Candidate C: nodes are contact patches, not objects.

    For each object, the patch where the hand meets it and the patch where it meets the table.
    Each node carries where it sits relative to the TCP, how spread out it is, and how many points
    support it, which is the local geometry descriptor in its cheapest honest form.
    """
    R, p = f["tcp_R"].astype(np.float64), f["tcp_p"].astype(np.float64)
    q = (f["pts"].astype(np.float64) - p) @ R
    lbl = f["lbl"]
    hand = q[lbl == HAND_ID]
    feats = []
    for oi in range(1, 5):
        obj = q[lbl == oi]
        if len(obj) < 5 or len(hand) < 5:
            feats.append(np.zeros(11))
            continue
        # hand-object contact patch: object points closest to the hand
        d = np.linalg.norm(obj[:, None, :] - hand[None, ::4, :], axis=2).min(1)
        patch = obj[d < np.percentile(d, 20)]
        if len(patch) < 3:
            feats.append(np.zeros(11))
            continue
        c = patch.mean(0)
        ext = patch.std(0)
        low = obj[obj[:, 2] > np.percentile(obj[:, 2], 80)]   # the support side of the object
        sup = low.mean(0) if len(low) else np.zeros(3)
        feats.append(np.concatenate([c, ext, sup, [float(d.min()), len(patch) / 100.0]]))
    return np.concatenate(feats).astype(np.float32)


def _keypoints(f: dict) -> np.ndarray:
    R, p = f["tcp_R"].astype(np.float64), f["tcp_p"].astype(np.float64)
    return (((f["joints"].astype(np.float64) - p) @ R).reshape(-1)).astype(np.float32)


def _world_cloud(f: dict, rng) -> np.ndarray:
    """Control: the same points, left in the camera frame instead of the TCP frame."""
    q = f["pts"].astype(np.float64)
    keep = np.linalg.norm(q - f["tcp_p"].astype(np.float64), axis=1) < RADIUS
    q = q[keep]
    if len(q) == 0:
        return np.zeros((NPTS, 3), np.float32)
    sel = rng.choice(len(q), NPTS, replace=len(q) < NPTS)
    return q[sel].astype(np.float32)


CANDIDATES = {
    "A  TCP-frame cloud, hand removed":
        ("cloud", lambda f, r: _local_cloud(f, True, False, r)),
    "A' TCP-frame cloud, hand kept":
        ("cloud", lambda f, r: _local_cloud(f, False, False, r)),
    "F  TCP cloud + gripper substituted":
        ("cloud", lambda f, r: _local_cloud(f, True, True, r)),
    "B  object poses rel. to TCP":
        ("vec", lambda f, r: _object_vec(f)),
    "C  contact-patch graph":
        ("vec", lambda f, r: _contact_graph(f)),
    "E  hand keypoints in TCP frame":
        ("vec", lambda f, r: _keypoints(f)),
    "-  camera-frame cloud (control)":
        ("cloud", lambda f, r: _world_cloud(f, r)),
}


# ---------------------------------------------------------------- policy


class PointEnc(nn.Module):
    def __init__(self, out=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
                                 nn.Linear(128, out))

    def forward(self, x):
        return self.mlp(x).max(1).values


class Policy(nn.Module):
    def __init__(self, kind: str, in_dim: int, out_dim: int = 10):
        super().__init__()
        self.kind = kind
        self.enc = PointEnc() if kind == "cloud" else nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, 256))
        self.head = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                  nn.Linear(128, out_dim))

    def forward(self, x):
        return self.head(self.enc(x))


def rot_err_deg(a6: np.ndarray, b6: np.ndarray) -> float:
    def to_R(v):
        x = v[:3] / (np.linalg.norm(v[:3]) + 1e-9)
        y = v[3:] - np.dot(v[3:], x) * x
        y = y / (np.linalg.norm(y) + 1e-9)
        return np.stack([x, y, np.cross(x, y)], 1)
    R = to_R(a6).T @ to_R(b6)
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def evaluate(pred: np.ndarray, gt: np.ndarray) -> dict:
    return dict(
        pos_mm=float(np.mean(np.linalg.norm(pred[:, :3] - gt[:, :3], axis=1)) * 1000),
        rot_deg=float(np.mean([rot_err_deg(a[3:9], b[3:9]) for a, b in zip(pred, gt)])),
        ap=float(np.mean(np.abs(pred[:, 9] - gt[:, 9]))),
    )


def main(src: Path, epochs: int, out: Path, split: str = "sequence", horizon: int = HORIZON) -> None:
    """split='sequence' is the honest evaluation; split='frame' is a deliberate upper bound.

    A random frame split lets the policy see frames adjacent to the ones it is tested on, so it
    measures whether the representation carries any usable signal at all, with generalisation
    removed from the question. If candidates beat the constant predictor under a frame split but
    not under a sequence split, the limit is the number of demonstrations rather than the
    representation, and no amount of representation work will fix it.
    """
    frames = pickle.loads(src.read_bytes())
    seqs = sorted({f["seq"] for f in frames})
    print(f"{len(frames)} frames, {len(seqs)} sequences, horizon {HORIZON} samples\n")

    # pair each frame with the frame HORIZON ahead in the same sequence
    pairs = []
    groups = sorted({(f["seq"], f.get("cam", "one")) for f in frames})
    for s, c in groups:
        sub = sorted([f for f in frames if f["seq"] == s and f.get("cam", "one") == c],
                     key=lambda f: f["idx"])
        for i in range(len(sub) - horizon):
            pairs.append((sub[i], action_of(sub[i], sub[i + horizon])))
    print(f"{len(pairs)} (observation, action) pairs\n")

    results: dict[str, list] = {}
    for name, (kind, adapt) in CANDIDATES.items():
        per_fold = []
        cams = sorted({f.get("cam", "one") for f, _ in pairs})
        folds = {"sequence": seqs, "camera": cams}.get(split, list(range(3)))
        rs = np.random.default_rng(1)
        assign = rs.integers(0, 3, len(pairs))
        for fi, held in enumerate(folds):
            rng = np.random.default_rng(0)
            if split == "sequence":
                tr = [(f, a) for f, a in pairs if f["seq"] != held]
                te = [(f, a) for f, a in pairs if f["seq"] == held]
            elif split == "camera":
                # Train on some viewpoints, test on one never seen. A representation expressed in
                # the TCP frame should be unaffected; one in the camera frame should collapse.
                tr = [(f, a) for f, a in pairs if f.get("cam") != held]
                te = [(f, a) for f, a in pairs if f.get("cam") == held]
            else:
                tr = [p_ for p_, k in zip(pairs, assign) if k != held]
                te = [p_ for p_, k in zip(pairs, assign) if k == held]
            if len(te) < 20 or len(tr) < 50:
                continue
            Xtr = np.stack([adapt(f, rng) for f, _ in tr])
            Xte = np.stack([adapt(f, rng) for f, _ in te])
            Ytr = np.stack([a for _, a in tr])
            Yte = np.stack([a for _, a in te])

            # the control: ignore the observation entirely and predict the training mean
            const = np.repeat(Ytr.mean(0, keepdims=True), len(Yte), 0)

            mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
            if kind == "cloud":
                mu, sd = Xtr.mean((0, 1), keepdims=True), Xtr.std((0, 1), keepdims=True) + 1e-6
            xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32, device=DEV)
            xe = torch.tensor((Xte - mu) / sd, dtype=torch.float32, device=DEV)
            ymu, ysd = Ytr.mean(0, keepdims=True), Ytr.std(0, keepdims=True) + 1e-6
            yt = torch.tensor((Ytr - ymu) / ysd, dtype=torch.float32, device=DEV)

            torch.manual_seed(0)
            net = Policy(kind, Xtr.shape[-1]).to(DEV)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            n = len(xt)
            for ep in range(epochs):
                perm = torch.randperm(n, device=DEV)
                for i in range(0, n, 64):
                    b = perm[i:i + 64]
                    opt.zero_grad()
                    loss = nn.functional.smooth_l1_loss(net(xt[b]), yt[b])
                    loss.backward()
                    opt.step()
            net.eval()
            with torch.no_grad():
                pred = net(xe).cpu().numpy() * ysd + ymu
            per_fold.append((evaluate(pred, Yte), evaluate(const, Yte)))
        if per_fold:
            results[name] = per_fold
        m = {k: float(np.mean([f[0][k] for f in per_fold])) for k in ("pos_mm", "rot_deg", "ap")}
        c = {k: float(np.mean([f[1][k] for f in per_fold])) for k in ("pos_mm", "rot_deg", "ap")}
        print(f"{name:36} pos {m['pos_mm']:6.1f}mm  rot {m['rot_deg']:5.1f}deg  "
              f"ap {m['ap']:.3f}   (constant baseline {c['pos_mm']:.1f}mm)", flush=True)

    out.write_text(json.dumps({k: [list(x) for x in v] for k, v in results.items()}, indent=2,
                              default=float))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--src", default="../data/out/stage2_frames.pkl")
    a.add_argument("--epochs", type=int, default=60)
    a.add_argument("--out", default="../data/out/stage2_bakeoff.json")
    a.add_argument("--split", default="sequence", choices=["sequence", "frame", "camera"])
    a.add_argument("--horizon", type=int, default=HORIZON)
    args = a.parse_args()
    print(f"split={args.split}, horizon={args.horizon}\n")
    main(Path(args.src), args.epochs, Path(args.out), args.split, args.horizon)
