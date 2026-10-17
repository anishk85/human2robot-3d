# `stage1/src` — what each module belongs to

These modules stay in one flat directory on purpose. They import each other directly
(`from multiview import ROOT`, `import hand_backends as hb`, `import tcp_frames as tf`), so moving
them into per-experiment packages would break every import and buy nothing. The organisation lives
in `experiments/`, which names the scripts each approach owns; this file is the reverse lookup.

| module | experiment | role |
|---|---|---|
| `hand_backends.py` | 01 | pluggable hand backends behind one `HandFrame` interface |
| `wilor_full.py` | 01 | WiLoR ViT-H wrapper, including the left-hand mirroring |
| `hamer_full.py` | 01 | HaMeR wrapper, same interface |
| `eval_hamer_vs_wilor.py` | 01 | the two models on identical crops |
| `pose_quality.py` | 01, 02 | jitter, bone CV, per-clip screening |
| `viz_hocap_hands.py`, `viz_hocap_separate.py` | 01 | per-method hand visuals |
| `tcp.py`, `tcp_frames.py` | 02 | the virtual TCP and its frame conventions |
| `eval_tcp.py` | 02 | TCP accuracy against ground truth |
| `crop_correction.py` | 03 | the rotation a slanted crop induces |
| `error_decomposition.py` | 03 | bias vs scatter, in-plane vs tilt, and the floor |
| `pnp_pose.py` | 03 | SQPnP plus RANSAC plus LM placement |
| `eval_ho3d.py`, `eval_hocap.py`, `viz_eval.py` | 04 | the contaminated and the clean benchmark |
| `multiview.py`, `eval_multiview.py`, `check_extrinsics.py` | 05 | triangulation and the epipolar guard |
| `da3_depth.py`, `depth_backends.py` | 06 | Depth Anything 3 and the sensor comparison |
| `object_pose.py`, `object_fit.py` | 07 | tabletop-constrained 6D fit |
| `symmetry_check.py` | 07 | why ADD is the wrong metric here |
| `check_obj_gt.py`, `viz_object_pose.py` | 07 | ground-truth sanity and fit visuals |
| `occlusion_study.py` | 08 | what an occlusion prior would be worth |
| `video_inpaint.py` | 09 | E2FGVI with the mmcv stubs and the 60x108 padding |
| `phantom_overlay.py`, `phantom_e2e.py`, `inpaint.py` | 09 | mask, gripper draw, full swap |
| `shared_bias.py`, `per_axis_bias.py` | 10 | does the tracker's bias replicate, and on which axis |
| `correction_loop.py` | 10 | the retry half, in closed form and in simulation |
| `loop_appearance_test.py`, `loop_appearance_split.py` | 10 | the embodiment-swap test |
| `plot_shared_bias.py`, `plot_per_axis.py`, `plot_embodiment_swap.py` | 10 | its figures |
| `own_calib.py`, `own_pipeline.py` | 11 | tag calibration and the pipeline on our own clips |
| `stage2_dataset.py`, `stage2_bakeoff.py`, `plot_stage2.py` | 12 | the representation race |
| `export_trajectory.py` | 13 | stage 1 output into a robot-executable trajectory |
| `mano_convert.py`, `mano_layer.py`, `mano_fit.py` | shared | MANO loading without chumpy, and a minimal forward pass |
| `pipeline.py`, `scene.py`, `refine.py`, `static_filter.py` | shared | the original two-pass clip pipeline |
| `fetch_video.py`, `screen_clips.py` | shared | getting and screening internet clips |

Anything named `viz_*` or `plot_*` only draws; nothing downstream depends on it.
