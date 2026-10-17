# Stage 1 — monocular video → virtual-TCP trajectory + TCP-frame point clouds

This directory contains the monocular and multi-view perception pipeline, runnable on an 8 GB GPU.

## Install

```bash
pip3 install -r requirements.txt     # mediapipe + rerun-sdk are the only new pieces
```

First depth run downloads ~1.5 GB of weights from HuggingFace.

## Run

```bash
cd src

# 1. get a clip (URL or local file) and normalise it to 720p / 30 fps
python3 fetch_video.py "<youtube-url>"

# 2. keep only camera-static segments (replaces the SLAM stage we deliberately avoid)
python3 static_filter.py ../data/clips/<clip>_720p30.mp4

# 3. perception + geometry → stage1.npz
python3 pipeline.py ../data/clips/static/<clip>_seg00.mp4 --max-frames 300

# 4. look at it
python3 viz_rerun.py ../data/out/<clip>_seg00/stage1.npz --video ../data/clips/static/<clip>_seg00.mp4
# no GUI? burn an overlay instead:
python3 viz_rerun.py ../data/out/<clip>_seg00/stage1.npz --video <same> --mp4 ../data/out/overlay.mp4
```

`tests/test_math.py` checks the geometry and grasp logic with no models or video needed.

## What comes out

| key | shape | meaning |
|---|---|---|
| `tcp_pos` | (T,3) | virtual TCP in metres, camera frame |
| `tcp_rot6d` | (T,6) | 6D rotation, the parameterisation DP3 consumes |
| `aperture` | (T,) | normalised thumb-index distance |
| `grasp` | (T,) | contact-interval flag |
| `cloud` | (T,1024,3) | TCP-frame, hand-removed, contact-latched point cloud |
| `valid` | (T,) | frames where the hand and its depth were trustworthy |
| `scale` | scalar | per-clip depth scale factor from the hand-span prior |

`cloud` + `tcp_*` is exactly a DP3 training sample, so stage 2 is a data-loader away.

## Choosing test clips

The pipeline assumes a roughly fixed camera and a visible hand. Good first candidates:
top-down cooking videos (chopping, pouring), workshop or assembly clips, ironing or folding
clips — the kind shown in the reference figures. Search terms that tend to give fixed
cameras: "top view cooking", "fixed camera woodworking", "overhead desk assembly".

Avoid, for now: handheld vlogs, fast cuts, gloved hands, two-hand occlusion-heavy tasks.

## Backend swap path

`config.yaml` selects backends. Today: MediaPipe hands + Depth-Anything-V2-Metric. For the
paper: WiLoR or HaWoR hands (register at mano.is.tue.mpg.de **now**, approval takes days)
and MoGe-2 depth, which also predicts intrinsics instead of our 0.8·width fallback.
`hand_backends.WiLoRHand` is the stub to fill in.
