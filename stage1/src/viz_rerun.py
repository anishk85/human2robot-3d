"""Visualise stage-1 output the way the reference figures do: 2D skeleton + 3D world view.

    python viz_rerun.py ../data/out/<clip>/stage1.npz --video ../data/clips/<clip>.mp4

Opens the rerun viewer with the camera frustum, the TCP axes, the hand skeleton and the
TCP-frame cloud, so you can check by eye that the hand sits ON the object at grasp time
rather than floating in front of it. That eyeball check is acceptance gate 3.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from hand_backends import EDGES
from tcp import six_d_to_rot


def main(npz: Path, video: Path | None, stride: int = 1) -> None:
    import rerun as rr

    d = np.load(npz)
    pos, rot6d, cloud = d["tcp_pos"], d["tcp_rot6d"], d["cloud"]
    grasp, valid, uv, K = d["grasp"], d["valid"], d["uv"], d["K"]
    fps = float(d["fps"])

    rr.init("stage1", spawn=True)
    cap = cv2.VideoCapture(str(video)) if video else None

    for t in range(0, len(pos), stride):
        rr.set_time_seconds("t", t / fps)
        if cap is not None:
            ok, frame = cap.read()
            if ok:
                rr.log("cam/image", rr.Image(frame[:, :, ::-1]))
                if valid[t]:
                    segs = [[uv[t][i], uv[t][j]] for i, j in EDGES]
                    rr.log("cam/image/hand", rr.LineStrips2D(segs, colors=[0, 200, 255]))
        if not valid[t]:
            continue

        R = six_d_to_rot(rot6d[t])
        rr.log("world/cam", rr.Pinhole(image_from_camera=K, width=int(K[0, 2] * 2), height=int(K[1, 2] * 2)))
        rr.log("world/tcp", rr.Transform3D(translation=pos[t], mat3x3=R, axis_length=0.05))
        pts_world = cloud[t] @ R.T + pos[t]
        colour = [255, 120, 0] if grasp[t] else [140, 140, 160]
        rr.log("world/cloud", rr.Points3D(pts_world, colors=colour, radii=0.002))
        rr.log("world/tcp_path", rr.LineStrips3D([pos[max(0, t - 60):t + 1]], colors=[0, 255, 140]))

    if cap is not None:
        cap.release()


def overlay_mp4(npz: Path, video: Path, out: Path) -> None:
    """Fallback when rerun is unavailable: burn the 2D skeleton + grasp state into an mp4."""
    d = np.load(npz)
    uv, valid, grasp, ap = d["uv"], d["valid"], d["grasp"], d["aperture"]
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for t in range(len(uv)):
        ok, frame = cap.read()
        if not ok:
            break
        if valid[t]:
            for i, j in EDGES:
                cv2.line(frame, tuple(uv[t][i].astype(int)), tuple(uv[t][j].astype(int)), (255, 200, 0), 2)
            for p in uv[t]:
                cv2.circle(frame, tuple(p.astype(int)), 3, (0, 255, 255), -1)
            tcp_px = 0.5 * (uv[t][4] + uv[t][8])
            cv2.circle(frame, tuple(tcp_px.astype(int)), 8, (0, 0, 255) if grasp[t] else (0, 255, 0), 2)
            cv2.putText(frame, f"aperture {ap[t]:.2f} {'GRASP' if grasp[t] else ''}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        vw.write(frame)
    cap.release(); vw.release()
    print("wrote", out)


if __name__ == "__main__":
    a_ = argparse.ArgumentParser()
    a_.add_argument("npz")
    a_.add_argument("--video", default=None)
    a_.add_argument("--mp4", default=None, help="write an overlay mp4 instead of opening rerun")
    a_.add_argument("--stride", type=int, default=1)
    a = a_.parse_args()
    if a.mp4:
        overlay_mp4(Path(a.npz), Path(a.video), Path(a.mp4))
    else:
        main(Path(a.npz), Path(a.video) if a.video else None, a.stride)
