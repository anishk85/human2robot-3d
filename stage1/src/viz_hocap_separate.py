"""One panel per method, cropped to the hand, so each prediction can be judged on its own."""
from __future__ import annotations
from pathlib import Path
import cv2, numpy as np, yaml
from eval_ho3d import procrustes_align
from hand_backends import EDGES
import depth_backends as dep, hand_backends as hb
from mano_fit import ManoFitter
from wilor_full import WiLoRFull

ROOT = Path("../../third_party/hocap/datasets")
OUT = Path("../../experiments/01_hand_pose_backends/figures")
GREEN, RED, BLUE, ORANGE = (90,230,90), (60,60,240), (250,170,60), (40,160,255)


def K_of(s):
    c = yaml.safe_load(open(ROOT/"calibration/intrinsics"/f"{s}.yaml"))["color"]
    return np.array([[c["fx"],0,c["ppx"]],[0,c["fy"],c["ppy"]],[0,0,1]], np.float32)


def proj(p, K):
    uv = (K @ p.T).T
    return uv[:, :2]/uv[:, 2:3]


def crop_around(img, uv_ref, size=380, margin=2.2):
    c = uv_ref.mean(0)
    half = max((uv_ref.max(0)-uv_ref.min(0)).max(), 60.0)*margin/2
    x0,y0 = int(max(0,c[0]-half)), int(max(0,c[1]-half))
    x1,y1 = int(min(img.shape[1],c[0]+half)), int(min(img.shape[0],c[1]+half))
    patch = img[y0:y1, x0:x1]
    if patch.size == 0: return np.zeros((size,size,3),np.uint8), np.array([0,0]), 1.0
    s = size/max(patch.shape[:2])
    patch = cv2.resize(patch, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    canvas = np.zeros((size,size,3), np.uint8)
    canvas[:patch.shape[0], :patch.shape[1]] = patch[:size,:size]
    return canvas, np.array([x0,y0]), s


def draw(vis, uv, col, t=2):
    for i,j in EDGES:
        cv2.line(vis, tuple(uv[i].astype(int)), tuple(uv[j].astype(int)), col, t, cv2.LINE_AA)
    for q in uv:
        cv2.circle(vis, tuple(q.astype(int)), 3, (255,255,255), -1, cv2.LINE_AA)


def main(seq="20231025_170231", cam="105322251564", side="right", n=4, stride=90):
    K = K_of(cam); d = ROOT/f"subject_1/{seq}/{cam}"
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=side)
    dm = dep.DepthAnythingV2Metric(); wf = WiLoRFull()
    want = 0 if side=="right" else 1

    recs = []
    for lp in sorted(d.glob("label_*.npz"))[::stride]:
        idx = lp.stem.split("_")[1]; ip = d/f"color_{idx}.jpg"
        if not ip.exists(): continue
        img = cv2.imread(str(ip)); lab = np.load(lp, allow_pickle=True)
        gt = lab["hand_joints_3d"][want].astype(np.float64)
        if not np.isfinite(gt).all() or np.allclose(gt,-1): continue
        hf = det(img)
        if not hf.ok: continue
        z = dep.sample_depth(dm(img), hf.uv)
        pts = dep.unproject(hf.uv, z, K)
        s = dep.ADULT_HAND_SPAN_M/max(np.linalg.norm(pts[12]-pts[0]),1e-6)
        pts = dep.unproject(hf.uv, z*s, K)
        r = wf(img, is_right=(side=="right"))
        recs.append(dict(idx=idx, img=img, gt=gt, lift=pts,
                         wf=None if r is None else r["joints_rel"]))
        if len(recs) >= n: break

    mano = "../models/mano/MANO_RIGHT.npz" if side=="right" else "../models/mano/MANO_LEFT.npz"
    fit = ManoFitter(mano).fit_sequence(np.stack([r["lift"] for r in recs]),
                                        np.ones((len(recs),21),bool), iters=250).landmarks

    rows = []
    for k,r in enumerate(recs):
        gt_uv = proj(r["gt"], K)
        panels = [("ground truth", gt_uv, GREEN, None),
                  ("depth lifting", proj(procrustes_align(r["lift"], r["gt"]), K), RED,
                   np.linalg.norm(procrustes_align(r["lift"],r["gt"])-r["gt"],axis=1).mean()*1000),
                  ("MANO fit", proj(procrustes_align(fit[k], r["gt"]), K), BLUE,
                   np.linalg.norm(procrustes_align(fit[k],r["gt"])-r["gt"],axis=1).mean()*1000)]
        if r["wf"] is not None:
            panels.append(("WiLoR-full", proj(procrustes_align(r["wf"], r["gt"]), K), ORANGE,
                           np.linalg.norm(procrustes_align(r["wf"],r["gt"])-r["gt"],axis=1).mean()*1000))
        tiles = []
        for name, uv, col, err in panels:
            canvas, off, sc = crop_around(r["img"], gt_uv)
            draw(canvas, (uv-off)*sc, col)
            bar = np.full((38, canvas.shape[1], 3), 22, np.uint8)
            txt = name if err is None else f"{name}  {err:.1f} mm"
            cv2.putText(bar, txt, (8,25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
            tiles.append(np.vstack([bar, canvas]))
        lab = np.full((tiles[0].shape[0], 90, 3), 22, np.uint8)
        cv2.putText(lab, f"f{r['idx']}", (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220),1,cv2.LINE_AA)
        rows.append(np.hstack([lab]+tiles))

    grid = np.vstack(rows)
    head = np.full((42, grid.shape[1], 3), 22, np.uint8)
    cv2.putText(head, f"HO-Cap {seq} ({side} hand) - each method shown separately, PA-aligned",
                (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235,235,235),1,cv2.LINE_AA)
    out = OUT/f"08_separate_{side}.png"
    cv2.imwrite(str(out), np.vstack([head, grid]))
    print("wrote", out, "with", len(rows), "frames")


if __name__ == "__main__":
    main()
    main(seq="20231025_165502", cam="037522251142", side="left")
