"""End-to-end Phantom-style embodiment swap on a real clip.

The full chain, on consecutive frames rather than samples, because the inpainting is temporal:

  detect hand            WiLoR detector, 21 keypoints per frame
  reconstruct hand       WiLoR ViT, MANO mesh of 778 vertices
  place it in the camera PnP plus the crop correction, which together took TCP rotation error
                         from 22.7 to about 9 degrees on this data
  mask                   project the mesh, grow along the forearm
  erase                  E2FGVI video inpainting, borrowing pixels from frames where the arm was
                         elsewhere, instead of diffusing colour inward as cv2.inpaint does
  draw the gripper       parallel jaws at the virtual TCP, opened to the measured aperture
  compose                the robotised demonstration

The output is what a policy would actually be trained on, which is the point: the human never
appears, and the gripper is where the hand was.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

import hand_backends as hb
from crop_correction import apply as crop_apply
from multiview import ROOT
from phantom_overlay import draw_gripper, extend_to_arm, gripper_model, hand_mask_from_mesh
from pnp_pose import place, solve_hand_pose
from tcp import scale_free_aperture, tcp_from_hand


def K_of(serial: str) -> np.ndarray:
    c = yaml.safe_load(open(ROOT / "calibration" / "intrinsics" / f"{serial}.yaml"))["color"]
    return np.array([[c["fx"], 0, c["ppx"]], [0, c["fy"], c["ppy"]], [0, 0, 1]], np.float64)


def main(seq: str, cam: str, side: str, start: int, n: int, step: int, scale: float,
         out_dir: Path, strip_path: Path) -> None:
    from video_inpaint import VideoInpainter
    from wilor_full import WiLoRFull

    K = K_of(cam)
    d = ROOT / "subject_1" / seq / cam
    det = hb.WiLoRDetectorHand("../models/wilor_detector.pt", conf=0.2, prefer=side)
    wf = WiLoRFull()
    mano_faces = np.asarray(wf.model.mano.faces_tensor.cpu().numpy(), np.int32)

    files = sorted(d.glob("color_*.jpg"))[start:start + n * step:step]
    print(f"{len(files)} consecutive frames from {seq}")

    frames, masks, tcps, kept = [], [], [], []
    for ip in files:
        img = cv2.imread(str(ip))
        if img is None:
            continue
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale)
        Ks = K * scale
        Ks[2, 2] = 1.0
        hf = det(img)
        r = wf(img, is_right=(side == "right"))
        if r is None or not hf.ok:
            continue
        J = r["joints_rel"].astype(np.float64)
        V = r["vertices"].astype(np.float64)
        V = V - V.mean(0) + J.mean(0)
        # crop correction first, then PnP for placement: the correction removes the rotation a
        # off-centre crop induces, which PnP would otherwise have to absorb
        centre = hf.uv.mean(0)
        J = crop_apply(J, centre, Ks)
        V = crop_apply(V, centre, Ks)
        sol = solve_hand_pose(J, hf.uv, Ks.astype(np.float32), None)
        if sol is None:
            continue
        R, t, _ = sol
        Vc, Jc = place(V, R, t), place(J, R, t)

        m = hand_mask_from_mesh(Vc, mano_faces, Ks, img.shape[:2], dilate=11)
        m = extend_to_arm(m, hf.uv[0], img)
        p_tcp, R_tcp, _ = tcp_from_hand(Jc.astype(np.float32), 0.015, 0.095)
        ap = scale_free_aperture(Jc.astype(np.float32))

        kept.append(ip.stem.split('_')[1])
        frames.append(img)
        masks.append(m)
        tcps.append((p_tcp, R_tcp, 0.004 + ap * 0.081, Ks))

    if len(frames) < 4:
        print(f"only {len(frames)} usable frames, need at least 4 for temporal inpainting")
        return
    print(f"{len(frames)} frames with hand reconstruction; running E2FGVI")

    inp = VideoInpainter()
    erased = inp(frames, masks)
    print("inpainting done; drawing grippers")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Frames with no usable reconstruction are dropped, so the i-th output is not the i-th input.
    # Anything that pairs these against the originals needs the mapping, not the position.
    (out_dir / "manifest.json").write_text(json.dumps(
        {f"robotised_{i:04d}.jpg": k for i, k in enumerate(kept)}, indent=2))
    composed = []
    for i, (img, m, bg, (p, Rt, width, Ks)) in enumerate(zip(frames, masks, erased, tcps)):
        gv, gf, gid = gripper_model(width)
        comp = draw_gripper(bg, (gv @ Rt.T) + p, gf, gid, Ks)
        composed.append(comp)
        cv2.imwrite(str(out_dir / f"robotised_{i:04d}.jpg"), comp)

    # a strip comparing the stages on a few frames
    picks = np.linspace(0, len(frames) - 1, min(4, len(frames))).astype(int)
    rows = []
    for i in picks:
        tiles = []
        for im, lab in ((frames[i], "human demonstration"),
                        (cv2.addWeighted(frames[i], 0.55,
                                         cv2.cvtColor(masks[i], cv2.COLOR_GRAY2BGR), 0.45, 0),
                         "hand + arm mask"),
                        (erased[i], "E2FGVI video inpainting"),
                        (composed[i], f"robotised, jaws {tcps[i][2]*1000:.0f} mm")):
            bar = np.full((30, im.shape[1], 3), 22, np.uint8)
            cv2.putText(bar, lab, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1,
                        cv2.LINE_AA)
            tiles.append(np.vstack([bar, im]))
        rows.append(np.hstack(tiles))
    grid = np.vstack(rows)
    head = np.full((42, grid.shape[1], 3), 22, np.uint8)
    cv2.putText(head, "End-to-end embodiment swap: WiLoR mesh -> crop correction + PnP -> "
                      "E2FGVI inpainting -> gripper at the virtual TCP",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.imwrite(str(strip_path), np.vstack([head, grid]))
    print(f"wrote {strip_path}")
    print(f"wrote {len(composed)} robotised frames to {out_dir}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="20231025_170231")
    a.add_argument("--cam", default="105322251564")
    a.add_argument("--hand", default="right")
    a.add_argument("--start", type=int, default=80)
    a.add_argument("--n", type=int, default=16)
    a.add_argument("--step", type=int, default=4)
    a.add_argument("--scale", type=float, default=0.75)
    a.add_argument("--outdir", default="../data/out/robotised")
    a.add_argument("--strip", default="../../experiments/09_phantom_embodiment_swap/figures/12_phantom_e2e.png")
    args = a.parse_args()
    main(args.seq, args.cam, args.hand, args.start, args.n, args.step, args.scale,
         Path(args.outdir), Path(args.strip))
