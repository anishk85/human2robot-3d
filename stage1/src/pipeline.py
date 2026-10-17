"""Stage-1 pipeline: monocular video → virtual-TCP trajectory + TCP-frame point clouds.

Two passes over the clip, because the metric scale is a per-clip quantity:

  pass 1  hand landmarks + metric depth (kept at half resolution in RAM) + hand spans
          → one scale factor for the whole clip, so scale never drifts mid-demonstration
  pass 2  apply scale, build the TCP frame, remove hand pixels, crop, latch, sample

Output (data/out/<clip>/stage1.npz):
  tcp_pos    (T,3)      metres, camera frame
  tcp_rot6d  (T,6)
  aperture   (T,)
  grasp      (T,) bool
  cloud      (T,N,3)    TCP-frame, hand removed, contact-latched
  valid      (T,) bool
  K, scale, fps
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

import depth_backends as dep
import hand_backends as hb
import refine
import scene as sc
import tcp as tcpmod


def run(video: Path, cfg: dict, out_dir: Path, max_frames: int | None = None,
        depth_stride: int = 2) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    hand = hb.build(cfg["hand"])
    depth_model = dep.build(cfg["depth"])

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames:
        n_total = min(n_total, max_frames)

    frames_uv, frames_local, depths, spans, oks, zs = [], [], [], [], [], []
    kconfs: list[np.ndarray] = []      # per-landmark confidence, when the backend reports it
    K_full = None

    # ---------------- pass 1: perception ----------------
    for _ in tqdm(range(n_total), desc="pass1 hand+depth"):
        ok, frame = cap.read()
        if not ok:
            break
        if K_full is None:
            h, w = frame.shape[:2]
            K_full = dep.intrinsics_from_focal_frac(w, h, cfg["depth"]["fallback_focal_frac"])

        hf = hand(frame)
        d = depth_model(frame)[::depth_stride, ::depth_stride].astype(np.float16)
        depths.append(d)

        if not hf.ok:
            oks.append(False); frames_uv.append(np.zeros((21, 2), np.float32))
            frames_local.append(None); spans.append(np.nan); zs.append(np.full(21, np.nan, np.float32))
            kconfs.append(np.zeros(21, np.float32))
            continue
        z = dep.sample_depth(d.astype(np.float32), hf.uv / depth_stride)
        pts_cam = dep.unproject(hf.uv, z, K_full)
        # reject frames where depth at the hand is missing or absurd
        good = np.isfinite(pts_cam).all() and 0.15 < float(np.nanmedian(z)) < 4.0
        oks.append(bool(good))
        frames_uv.append(hf.uv); frames_local.append(hf.xyz_local)
        zs.append(z.astype(np.float32))
        kconfs.append(hf.kconf if hf.kconf is not None else np.ones(21, np.float32))
        spans.append(tcpmod.hand_span(pts_cam) if good else np.nan)
    cap.release()

    T = len(depths)
    oks = np.array(oks, bool)
    uv_arr = np.stack(frames_uv[:T]).astype(np.float32)
    z_arr = np.stack(zs[:T]).astype(np.float32)

    rcfg = cfg.get("refine", {})
    max_gap = int(rcfg.get("max_gap_frames", 5))
    uv_arr, filled = refine.interpolate_gaps(uv_arr, oks, max_gap)
    z_arr, _ = refine.interpolate_gaps(z_arr, oks, max_gap)
    z_arr = refine.temporal_median(z_arr, filled, int(rcfg.get("median_window", 5)))
    # Smooth the landmarks themselves. Measured per-landmark jitter was a uniform 17-22% of
    # palm width across every joint including the wrist, which is whole-hand shake introduced
    # by re-cropping and re-estimating each frame rather than per-fingertip error. A short
    # median window removes it without visibly lagging the motion.
    uv_arr = refine.temporal_median(uv_arr, filled, int(rcfg.get("uv_median", 3)))

    local_arr = np.stack([x if x is not None else np.full((21, 3), np.nan, np.float32)
                          for x in frames_local[:T]]).astype(np.float32)
    mode = rcfg.get("enforce_skeleton", False)
    if not np.isfinite(local_arr).any():
        mode = False            # backend has no 3D landmarks; 3D comes from depth instead
    if mode == "auto":
        # Projection trades detector detail for geometric consistency. Measured across clips it
        # helps only where the grasp signal is weak: on a clip whose closure span was 0.32 it
        # lifted the span to 0.54 and merged a fragmented grasp into one interval, while on
        # clips already spanning 0.85 it cut contrast. So decide per clip from the raw signal.
        raw_cl = np.array([tcpmod.closure_signal(local_arr[t], cfg["tcp"]["closed_ratio"],
                                                 cfg["tcp"]["open_ratio"])
                           if filled[t] and np.isfinite(local_arr[t]).all() else np.nan
                           for t in range(T)], np.float32)
        good = raw_cl[np.isfinite(raw_cl)]
        span = float(np.quantile(good, 0.95) - np.quantile(good, 0.10)) if good.size else 0.0
        thresh = float(rcfg.get("skeleton_span_thresh", 0.5))
        mode = "rigid" if span < thresh else False
        print(f"  raw closure span {span:.2f} vs threshold {thresh:.2f} -> "
              f"skeleton projection {'ON' if mode else 'OFF'}")
    if mode == "rigid":
        local_arr = refine.enforce_skeleton_rigid(local_arr, filled)
        frames_local = [local_arr[t] if filled[t] else None for t in range(T)]
    elif mode:
        local_arr = refine.enforce_skeleton(local_arr, filled)
        frames_local = [local_arr[t] if filled[t] else None for t in range(T)]
    n_recovered = int(filled.sum() - oks.sum())
    oks = filled

    raw_scale = dep.clip_scale_factor(spans)
    scale, scale_ok = refine.clamp_scale(raw_scale)
    print(f"{T} frames | hand found {int(oks.sum())} "
          f"(+{n_recovered} recovered by gap interpolation) | "
          f"depth scale x{scale:.3f}" + ("" if scale_ok else f" (CLAMPED from x{raw_scale:.2f} — "
          "span prior and depth prior disagree; intrinsics are the likely cause)"))

    K_ds = K_full.copy()
    K_ds[:2] /= depth_stride                       # intrinsics for the half-res depth map

    # ---------------- pass 2: geometry ----------------
    cap = cv2.VideoCapture(str(video))
    tcfg, scfg = cfg["tcp"], cfg["scene"]
    filt_p = tcpmod.OneEuro(tcfg["oneeuro_freq"], tcfg["oneeuro_mincutoff"], tcfg["oneeuro_beta"])
    pos, rot6d, ap, clouds, valid, radii, closure = [], [], [], [], [], [], []

    for t in tqdm(range(T), desc="pass2 tcp+cloud"):
        ok, frame = cap.read()
        if not ok:
            break
        if not oks[t]:
            pos.append(np.zeros(3, np.float32)); rot6d.append(np.zeros(6, np.float32))
            ap.append(np.nan)     # NaN, not 1.0: a forced "open" would split contact intervals
            closure.append(np.nan)
            clouds.append(np.zeros((0, 3), np.float32)); valid.append(False)
            continue

        uv = uv_arr[t]
        dmap = depths[t].astype(np.float32)
        z = z_arr[t] * scale
        pts_cam = dep.unproject(uv, z, K_full)

        p, R, _ = tcpmod.tcp_from_hand(pts_cam, tcfg["aperture_min_m"], tcfg["aperture_max_m"])
        local = frames_local[t]
        src = local if local is not None else pts_cam
        a = tcpmod.scale_free_aperture(src, tcfg["closed_ratio"], tcfg["open_ratio"])
        closure.append(tcpmod.closure_signal(src, tcfg["closed_ratio"], tcfg["open_ratio"]))
        p = filt_p(p)
        pos.append(p); rot6d.append(tcpmod.rot_to_6d(R)); ap.append(a)

        mask = sc.hand_mask(uv / depth_stride, dmap.shape, max(3, scfg["hand_dilate_px"] // depth_stride))
        cloud_cam = sc.depth_to_cloud(dmap, K_ds, scale=scale, drop_mask=mask, stride=1)
        cloud_local = sc.to_tcp_frame(cloud_cam, p, R)
        radius = refine.adaptive_radius(np.linalg.norm(cloud_local, axis=1), scfg["roi_radius_m"],
                                        int(scfg.get("min_roi_points", 200)))
        cloud_tcp = sc.crop_sphere(cloud_local, radius)
        radii.append(radius)
        clouds.append(cloud_tcp)                  # latch + FPS applied after grasp flags exist
        valid.append(True)
    cap.release()

    ap = np.array(ap, np.float32)
    pos_arr = np.stack(pos).astype(np.float32)
    valid_arr = np.array(valid, bool)
    if rcfg.get("reject_on", "metric") == "lateral":
        valid_arr, n_dropped = refine.reject_lateral_outliers(
            uv_arr, valid_arr, float(rcfg.get("max_palm_per_frame", 1.2)))
        reject_desc = f"{float(rcfg.get('max_palm_per_frame', 1.2)):.1f} palm widths/frame"
    else:
        valid_arr, n_dropped = refine.reject_velocity_outliers(
            pos_arr, valid_arr, float(rcfg.get("max_step_m", 0.05)))
        reject_desc = f"{float(rcfg.get('max_step_m', 0.05))*30:.1f} m/s"
    valid_arr, n_short = refine.drop_short_runs(valid_arr, int(rcfg.get("min_run_frames", 5)))
    if n_short:
        print(f"  dropped {n_short} isolated frames in runs shorter than "
              f"{int(rcfg.get('min_run_frames', 5))} frames")
    if n_dropped or n_short:
        print(f"  dropped {n_dropped} frames exceeding {reject_desc}")
        ap[~valid_arr] = np.nan
    valid = valid_arr.tolist()
    ap_valid = np.isfinite(ap)
    ap = refine.temporal_median(ap[:, None], ap_valid, int(rcfg.get("aperture_median", 7)))[:, 0]
    ap_filled, _ = refine.interpolate_gaps(ap, ap_valid, int(rcfg.get("max_gap_frames", 5)))
    ap_filled = np.where(np.isfinite(ap_filled), ap_filled, 1.0)
    cl = np.array(closure, np.float32)
    cl[~valid_arr] = np.nan
    cl_filled, _ = refine.interpolate_gaps(cl, np.isfinite(cl), int(rcfg.get("max_gap_frames", 5)))
    cl_filled = np.where(np.isfinite(cl_filled), cl_filled, 0.0)
    cl_filled = refine.temporal_median(cl_filled[:, None], np.isfinite(cl_filled),
                                       int(rcfg.get("aperture_median", 7)))[:, 0]
    grasp, (enter_th, exit_th) = refine.grasp_from_closure(
        cl_filled, valid_arr, tcfg["grasp_min_frames"])
    print(f"  closure thresholds from this clip: enter {enter_th:.2f} / exit {exit_th:.2f} "
          f"-> {int(grasp.sum())} grasp frames")

    latch = sc.ContactLatch()
    packed = np.zeros((len(clouds), scfg["n_points"], 3), np.float32)
    for t, c in enumerate(clouds):
        c = latch.update(c, bool(grasp[t]) if t < len(grasp) else False)
        packed[t] = sc.fps_sample(c, scfg["n_points"], seed=t)

    out = out_dir / "stage1.npz"
    np.savez_compressed(
        out, tcp_pos=np.array(pos, np.float32), tcp_rot6d=np.array(rot6d, np.float32),
        aperture=ap, closure=cl_filled, grasp=grasp, cloud=packed, valid=np.array(valid, bool),
        roi_radius=np.array(radii, np.float32), scale_ok=scale_ok,
        kconf=np.stack(kconfs[:T]).astype(np.float32),
        uv=uv_arr,
        xyz_local=local_arr,
        K=K_full, scale=scale, fps=fps,
    )
    print("wrote", out, f"({out.stat().st_size / 1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("video")
    ap_.add_argument("--config", default="../config.yaml")
    ap_.add_argument("--out", default=None)
    ap_.add_argument("--max-frames", type=int, default=None)
    a = ap_.parse_args()
    cfg = yaml.safe_load(open(a.config))
    v = Path(a.video)
    run(v, cfg, Path(a.out or f"../data/out/{v.stem}"), a.max_frames)
