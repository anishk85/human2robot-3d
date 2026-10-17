"""Draw each method's 3D prediction back onto the hand images.

Everything is projected through the true HO-3D intrinsics, so what you see is the actual
prediction in the image, not a re-fit. Ground truth is green in every panel.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from eval_ho3d import load_gt, procrustes_align, project
from hand_backends import EDGES

IMG = Path(__file__).resolve().parents[2] / "images"
SEQ = Path("../data/ho3d/train/ABF12")


def draw_skel(vis, uv, colour, thick=2, dot=3):
    for i, j in EDGES:
        cv2.line(vis, tuple(uv[i].astype(int)), tuple(uv[j].astype(int)), colour, thick, cv2.LINE_AA)
    for q in uv:
        cv2.circle(vis, tuple(q.astype(int)), dot, colour, -1, cv2.LINE_AA)


def tile(img, panels, labels, scale=2):
    """panels: list of (uv, colour). Returns an upscaled image with all skeletons drawn."""
    vis = cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale))
    for uv, colour in panels:
        draw_skel(vis, uv * scale, colour)
    bar = np.full((34 * len(labels) + 8, vis.shape[1], 3), 24, np.uint8)
    for k, (txt, colour) in enumerate(labels):
        cv2.putText(bar, txt, (10, 26 + k * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)
    return np.vstack([bar, vis])


def main(n_tiles=6, stride=8):
    import depth_backends as dep
    import hand_backends as hb
    from mano_fit import ManoFitter

    metas = sorted((SEQ / "meta").glob("*.pkl"))
    rgbs = {p.stem: p for p in (SEQ / "rgb").glob("*.jpg")}
    pairs = [(m, rgbs[m.stem]) for m in metas if m.stem in rgbs][::stride][:n_tiles * 3]

    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer="right")
    depth_model = dep.DepthAnythingV2Metric()
    from wilor_full import WiLoRFull
    wf = WiLoRFull()

    frames, gts, Ks, lifts, dets, wfs = [], [], [], [], [], []
    for meta_p, rgb_p in pairs:
        gt = load_gt(meta_p)
        img = cv2.imread(str(rgb_p))
        if not gt or img is None:
            continue
        hf = det(img)
        if not hf.ok:
            continue
        K = gt["K"].astype(np.float32)
        gt_cam = gt["joints"] * np.array([1.0, -1.0, -1.0])
        dm = depth_model(img)
        z = dep.sample_depth(dm, hf.uv)
        pts = dep.unproject(hf.uv, z, K)
        s = dep.ADULT_HAND_SPAN_M / max(np.linalg.norm(pts[12] - pts[0]), 1e-6)
        pts = dep.unproject(hf.uv, z * s, K)
        r = wf(img)
        frames.append((meta_p.stem, img)); gts.append(gt_cam); Ks.append(K)
        lifts.append(pts); dets.append(hf.uv)
        wfs.append(r["joints_rel"] if r is not None else None)
        if len(frames) >= n_tiles:
            break

    gts_a = np.stack(gts); lifts_a = np.stack(lifts)
    vis_mask = np.ones((len(frames), 21), bool)
    occ_joints = [7, 8, 11, 12]
    lo, hi = int(len(frames) * 0.2), int(len(frames) * 0.8)
    vis_mask[lo:hi][:, occ_joints] = False
    fitter = ManoFitter("../models/mano/MANO_RIGHT.npz")
    fit = fitter.fit_sequence(lifts_a, vis_mask, iters=250).landmarks

    GREEN, RED, BLUE, ORANGE = (90, 230, 90), (60, 60, 240), (250, 170, 60), (40, 160, 255)

    def proj(p3, K):
        uv = (K @ p3.T).T
        return uv[:, :2] / uv[:, 2:3]

    # 1. depth lifting vs ground truth
    tiles = []
    for k, (name, img) in enumerate(frames):
        gt_uv = project(gts[k] * np.array([1.0, -1.0, -1.0]), Ks[k])
        lift_uv = proj(lifts[k], Ks[k])
        err = np.linalg.norm(lifts[k] - gts[k], axis=1).mean() * 1000
        tiles.append(tile(img, [(gt_uv, GREEN), (lift_uv, RED)],
                          [(f"f{name}  ground truth", GREEN),
                           (f"depth lifting   {err:.0f} mm", RED)]))
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)])
    cv2.imwrite(str(IMG / "31_hands_depth_lifting.png"), grid)
    print("wrote 31_hands_depth_lifting.png")

    # 2. inpainting: Procrustes-aligned so the pose is visible without the global error
    (IMG / "inpaint").mkdir(parents=True, exist_ok=True)
    tiles = []
    for k, (name, img) in enumerate(frames):
        gt_uv = project(gts[k] * np.array([1.0, -1.0, -1.0]), Ks[k])
        lift_uv = proj(procrustes_align(lifts[k], gts[k]), Ks[k])
        fit_uv = proj(procrustes_align(fit[k], gts[k]), Ks[k])
        hidden = np.flatnonzero(~vis_mask[k])
        vis_img = tile(img, [(gt_uv, GREEN), (lift_uv, RED), (fit_uv, BLUE)],
                       [(f"f{name}  GT green / lifted red / MANO-inpainted blue", (235, 235, 235)),
                        (f"{len(hidden)} joints hidden from the fit", (200, 200, 255))])
        for j in hidden:                      # ring the joints the fit had to invent
            cv2.circle(vis_img, tuple((fit_uv[j] * 2 + np.array([0, vis_img.shape[0] - img.shape[0] * 2])).astype(int)),
                       11, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(vis_img)
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)])
    cv2.imwrite(str(IMG / "inpaint" / "03_hands_inpainting.png"), grid)
    print("wrote inpaint/03_hands_inpainting.png")

    # 3. WiLoR-full, wrist-aligned to ground truth so its pose can be compared in-image
    (IMG / "wilor").mkdir(parents=True, exist_ok=True)
    tiles = []
    for k, (name, img) in enumerate(frames):
        if wfs[k] is None:
            continue
        gt_uv = project(gts[k] * np.array([1.0, -1.0, -1.0]), Ks[k])
        aligned = wfs[k] - wfs[k][0] + gts[k][0]
        err = np.linalg.norm((wfs[k] - wfs[k][0]) - (gts[k] - gts[k][0]), axis=1).mean() * 1000
        tiles.append(tile(img, [(gt_uv, GREEN), (proj(aligned, Ks[k]), ORANGE)],
                          [(f"f{name}  ground truth", GREEN),
                           (f"WiLoR-full (wrist-aligned)  {err:.1f} mm  CONTAMINATED", ORANGE)]))
    if tiles:
        grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)])
        cv2.imwrite(str(IMG / "wilor" / "01_hands_wilor_full.png"), grid)
        print("wrote wilor/01_hands_wilor_full.png")


if __name__ == "__main__":
    main()
