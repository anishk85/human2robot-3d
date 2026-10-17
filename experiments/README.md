# Experiments

One folder per approach that was actually tried, each with its own README stating the question, what
was done, the result, and the verdict. Folders are numbered in roughly the order the work happened,
not in order of importance.

| # | approach | verdict |
|---|---|---|
| 01 | [Hand pose backends](01_hand_pose_backends/) | WiLoR and HaMeR tie at 6.3 / 6.6 mm. PA-MPJPE hides rotation error. |
| 02 | [The virtual TCP](02_virtual_tcp/) | 11.0 mm position, 10.1 deg rotation. Position close to target, rotation not. |
| 03 | [Crop correction](03_rotation_fix_crop_correction/) | 24.4 -> **9.2 deg**. Floor with perfect inputs is 0.5 deg. |
| 04 | [Training contamination](04_training_contamination/) | HO-3D inflates WiLoR 3.6x. HO-Cap is the benchmark. |
| 05 | [Multi-view triangulation](05_multiview_triangulation/) | Works, but needs an epipolar guard against cross-view instance mismatch. |
| 06 | [Monocular depth, DA3](06_monocular_depth_da3/) | **Ties a real depth sensor**, 11.6 vs 11.7 mm. |
| 07 | [Object 6D pose](07_object_6d_tabletop_fit/) | **11.6 mm ADD-S**, 96% under 20 mm, with oracle mask and mesh. |
| 08 | [Occlusion prior](08_occlusion_prior/) | **Deprioritised.** 0 to 5% of frames occluded; a two-line baseline covers it. |
| 09 | [Phantom embodiment swap](09_phantom_embodiment_swap/) | Works end to end. Mask leaves the sleeve in frame. |
| 10 | [Self-correcting loop](10_self_correcting_loop/) | **Survives the embodiment swap**, f = +0.92. Cannot fix rotation. |
| 11 | [Our own recordings](11_own_recordings/) | Tag gives intrinsics and **metric scale**; two clips agree to 1%. |
| 12 | [Stage 2 bake-off](12_stage2_representation_bakeoff/) | Viewpoint invariance solved by B and E. Cross-demo generalisation untestable at n=4. |
| 13 | [Robot IK feasibility](13_robot_ik_feasibility/) | 82.4% of waypoints feasible in 6-DoF, 96.5% position-only. |

## Where things live

- **Source stays flat** in `stage1/src/`. The modules import each other directly
  (`from multiview import ROOT`, `import hand_backends as hb`), so splitting them into packages
  would break every import for no benefit. Each experiment README names the scripts it owns, and
  `stage1/src/README.md` maps the other way.
- **Figures** live in each experiment's `figures/`. Scripts write there directly.
- **Data and intermediate results** stay in `stage1/data/out/`, which is the working output
  directory scripts read and write. It is an execution cache; the records are these READMEs and benchmark summaries.
- **Dead ends and findings are preserved** in each experiment's README so they are not retried blindly.

## Recommended Reading Order

Start with root `README.md` for project architecture and setup, then review experiments 03, 07, 10, and 12,
which contain the key empirical findings.
