"""All 20 evaluation frames, each showing every method's prediction on the hand."""
from __future__ import annotations
from pathlib import Path
import cv2, numpy as np
from eval_ho3d import load_gt, procrustes_align, project
from hand_backends import EDGES
import depth_backends as dep, hand_backends as hb
from mano_fit import ManoFitter
from wilor_full import WiLoRFull

IMG = Path(__file__).resolve().parents[2] / "images"
SEQ = Path("../data/ho3d/train/ABF12")
GREEN, RED, BLUE, ORANGE = (90, 230, 90), (60, 60, 240), (250, 170, 60), (40, 160, 255)


def draw(vis, uv, c, s=1):
    for i, j in EDGES:
        cv2.line(vis, tuple((uv[i]*s).astype(int)), tuple((uv[j]*s).astype(int)), c, 2, cv2.LINE_AA)


def main(stride=60, n=20):
    metas = sorted((SEQ/"meta").glob("*.pkl"))
    rgbs = {p.stem: p for p in (SEQ/"rgb").glob("*.jpg")}
    pairs = [(m, rgbs[m.stem]) for m in metas if m.stem in rgbs][::stride][:n]
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2)
    dm_model = dep.DepthAnythingV2Metric()
    wf = WiLoRFull()

    recs = []
    for meta_p, rgb_p in pairs:
        gt = load_gt(meta_p); img = cv2.imread(str(rgb_p))
        if not gt or img is None: continue
        hf = det(img)
        if not hf.ok: continue
        K = gt["K"].astype(np.float32)
        gt_cam = gt["joints"]*np.array([1.,-1.,-1.])
        z = dep.sample_depth(dm_model(img), hf.uv)
        pts = dep.unproject(hf.uv, z, K)
        s = dep.ADULT_HAND_SPAN_M/max(np.linalg.norm(pts[12]-pts[0]),1e-6)
        pts = dep.unproject(hf.uv, z*s, K)
        r = wf(img)
        recs.append(dict(name=meta_p.stem, img=img, K=K, gt=gt_cam, lift=pts,
                         wf=None if r is None else r["joints_rel"]))

    L = np.stack([r["lift"] for r in recs])
    fit = ManoFitter("../models/mano/MANO_RIGHT.npz").fit_sequence(
        L, np.ones((len(recs),21),bool), iters=250).landmarks

    def proj(p, K):
        uv = (K @ p.T).T
        return uv[:, :2]/uv[:, 2:3]

    tiles = []
    for k, r in enumerate(recs):
        vis = cv2.resize(r["img"], (r["img"].shape[1], r["img"].shape[0]))
        gt_uv = project(r["gt"]*np.array([1.,-1.,-1.]), r["K"])
        # everything Procrustes-aligned so the POSE is comparable without the global offset
        draw(vis, gt_uv, GREEN)
        draw(vis, proj(procrustes_align(r["lift"], r["gt"]), r["K"]), RED)
        draw(vis, proj(procrustes_align(fit[k], r["gt"]), r["K"]), BLUE)
        if r["wf"] is not None:
            draw(vis, proj(procrustes_align(r["wf"], r["gt"]), r["K"]), ORANGE)
        e_l = np.linalg.norm(procrustes_align(r["lift"], r["gt"])-r["gt"],axis=1).mean()*1000
        e_f = np.linalg.norm(procrustes_align(fit[k], r["gt"])-r["gt"],axis=1).mean()*1000
        e_w = (np.linalg.norm(procrustes_align(r["wf"], r["gt"])-r["gt"],axis=1).mean()*1000
               if r["wf"] is not None else float("nan"))
        bar = np.full((60, vis.shape[1], 3), 22, np.uint8)
        cv2.putText(bar, f"f{r['name']}", (6,18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235,235,235),1,cv2.LINE_AA)
        cv2.putText(bar, f"lift {e_l:.0f}", (6,36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, RED,1,cv2.LINE_AA)
        cv2.putText(bar, f"inp {e_f:.0f}", (90,36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, BLUE,1,cv2.LINE_AA)
        cv2.putText(bar, f"wilor {e_w:.0f}", (170,36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, ORANGE,1,cv2.LINE_AA)
        cv2.putText(bar, "PA-aligned, mm", (6,54), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170,170,170),1,cv2.LINE_AA)
        tiles.append(np.vstack([bar, vis]))

    cols = 5
    rows = [np.hstack(tiles[i:i+cols]) for i in range(0, len(tiles)-len(tiles)%cols, cols)]
    grid = np.vstack(rows)
    head = np.full((40, grid.shape[1], 3), 22, np.uint8)
    cv2.putText(head, "20 HO-3D frames | green = ground truth, red = depth lifting, "
                      "blue = MANO fit, orange = WiLoR-full (trained on this data)",
                (10,26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235,235,235),1,cv2.LINE_AA)
    cv2.imwrite(str(IMG/"32_all20_methods.png"), np.vstack([head, grid]))
    print("wrote 32_all20_methods.png with", len(tiles), "frames")


if __name__ == "__main__":
    main()
