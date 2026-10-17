"""Draw every method's prediction on real HO-Cap hand images."""
from __future__ import annotations
from pathlib import Path
import cv2, numpy as np, yaml
from eval_ho3d import procrustes_align
from hand_backends import EDGES
import depth_backends as dep, hand_backends as hb
from mano_fit import ManoFitter
from wilor_full import WiLoRFull

ROOT = Path("../../third_party/hocap/datasets")
OUT  = Path("../../experiments/01_hand_pose_backends/figures")
SEQ, CAM, SIDE = "subject_1/20231025_165502", "037522251142", "left"
GREEN, RED, BLUE, ORANGE = (90,230,90), (60,60,240), (250,170,60), (40,160,255)


def K_of(s):
    c = yaml.safe_load(open(ROOT/"calibration/intrinsics"/f"{s}.yaml"))["color"]
    return np.array([[c["fx"],0,c["ppx"]],[0,c["fy"],c["ppy"]],[0,0,1]], np.float32)


def proj(p, K):
    uv = (K @ p.T).T
    return uv[:, :2]/uv[:, 2:3]


def draw(vis, uv, c, s=2, t=2):
    for i,j in EDGES:
        cv2.line(vis, tuple((uv[i]*s).astype(int)), tuple((uv[j]*s).astype(int)), c, t, cv2.LINE_AA)
    for q in uv:
        cv2.circle(vis, tuple((q*s).astype(int)), 3, c, -1, cv2.LINE_AA)


def main(n=6, stride=30):
    K = K_of(CAM)
    d = ROOT/SEQ/CAM
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=SIDE)
    dm = dep.DepthAnythingV2Metric()
    wf = WiLoRFull()

    recs = []
    for lp in sorted(d.glob("label_*.npz"))[::stride]:
        idx = lp.stem.split("_")[1]
        ip = d/f"color_{idx}.jpg"
        if not ip.exists(): continue
        img = cv2.imread(str(ip))
        lab = np.load(lp, allow_pickle=True)
        gt = lab["hand_joints_3d"][1].astype(np.float64)      # index 1 = left hand
        if not np.isfinite(gt).all() or np.allclose(gt, -1): continue
        hf = det(img)
        if not hf.ok: continue
        z = dep.sample_depth(dm(img), hf.uv)
        pts = dep.unproject(hf.uv, z, K)
        s = dep.ADULT_HAND_SPAN_M/max(np.linalg.norm(pts[12]-pts[0]),1e-6)
        pts = dep.unproject(hf.uv, z*s, K)
        r = wf(img, is_right=False)
        recs.append(dict(name=idx, img=img, gt=gt, lift=pts, det=hf.uv,
                         wf=None if r is None else r["joints_rel"]))
        if len(recs) >= n: break

    fit = ManoFitter("../models/mano/MANO_LEFT.npz").fit_sequence(
        np.stack([r["lift"] for r in recs]), np.ones((len(recs),21),bool), iters=250).landmarks

    tiles = []
    for k,r in enumerate(recs):
        vis = cv2.resize(r["img"], (r["img"].shape[1]*2, r["img"].shape[0]*2))
        gt_uv = proj(r["gt"], K)
        draw(vis, gt_uv, GREEN)
        draw(vis, proj(procrustes_align(r["lift"], r["gt"]), K), RED, t=1)
        draw(vis, proj(procrustes_align(fit[k], r["gt"]), K), BLUE, t=1)
        e = {}
        e["lift"] = np.linalg.norm(procrustes_align(r["lift"], r["gt"])-r["gt"],axis=1).mean()*1000
        e["inp"]  = np.linalg.norm(procrustes_align(fit[k], r["gt"])-r["gt"],axis=1).mean()*1000
        if r["wf"] is not None:
            draw(vis, proj(procrustes_align(r["wf"], r["gt"]), K), ORANGE, t=1)
            e["wilor"] = np.linalg.norm(procrustes_align(r["wf"], r["gt"])-r["gt"],axis=1).mean()*1000
        bar = np.full((64, vis.shape[1], 3), 22, np.uint8)
        cv2.putText(bar, f"frame {r['name']}   PA-aligned error", (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235,235,235),1,cv2.LINE_AA)
        cv2.putText(bar, f"GT", (8,46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN,1,cv2.LINE_AA)
        cv2.putText(bar, f"lift {e['lift']:.0f}mm", (48,46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED,1,cv2.LINE_AA)
        cv2.putText(bar, f"inpaint {e['inp']:.0f}mm", (168,46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLUE,1,cv2.LINE_AA)
        if "wilor" in e:
            cv2.putText(bar, f"WiLoR {e['wilor']:.1f}mm", (330,46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ORANGE,1,cv2.LINE_AA)
        tiles.append(np.vstack([bar, vis]))

    grid = np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, len(tiles)-len(tiles)%3, 3)])
    head = np.full((44, grid.shape[1], 3), 22, np.uint8)
    cv2.putText(head, "HO-Cap (NEITHER model trained on it) | green GT, red depth-lift, blue MANO fit, orange WiLoR-full",
                (10,29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235,235,235),1,cv2.LINE_AA)
    cv2.imwrite(str(OUT/"06_hands_all_methods.png"), np.vstack([head, grid]))
    print("wrote experiments/01_hand_pose_backends/figures/06_hands_all_methods.png with", len(tiles), "frames")


if __name__ == "__main__":
    main()
