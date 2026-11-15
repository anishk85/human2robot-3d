# Stage 2: Few-Demo Policy Learning from Bare-Hand Video

**Goal:** go from as few human videos as possible (1 per object) to a closed-loop UR5e pick-and-place policy, with no robot demonstrations. The policy must succeed at object placements it has never seen.

![Stage 2 pipeline](docs/oc_pipeline.svg)

> **Status (15 Nov 2026)**
> - ✅ Pipeline built and tested: skill extraction → MuJoCo env → replay baselines → synthetic demos → DP3 → closed-loop eval (12 unit tests).
> - ✅ Synthetic demos: 200 / 200 verified per object, from **one human video each**.
> - ✅ **Closed-loop results for all four objects.** DP3 succeeds at **52–96%** of unseen placements inside the training region (flask 96%, whitebox 76%, cardbox 60%, can 52%), and at **0%** with its point cloud zeroed on every object. It is using what it sees.
> - ⚠️ **Placements outside the training region: 4–26%.** This is the main open problem. A translation augmentation raised cardbox from 10% to 26%; the other objects were trained without it.
> - ⏳ Next: wider-region demos, ablations (`--use-state`, demo count, human vs hand-written skill), more seeds.

<table>
<tr>
<td align="center"><img src="docs/media/cardbox_interp_success.gif" width="360"><br><b>Unseen placement, inside the training region: success.</b><br>DP3 finds the box from its point cloud, carries it and places it on the green goal pad.</td>
<td align="center"><img src="docs/media/cardbox_extrap_failure.gif" width="360"><br><b>Box in the held-out outer ring: failure.</b><br>The policy reaches for the box but pushes and tips it instead of grasping it.</td>
</tr>
</table>

The design follows what the literature shows works with 1–10 demos (details below). Three ideas carry it:
1. **Object-relative motion.** The human demo is re-expressed relative to the object and the goal, then retargeted to new placements (as in DITTO, ORION and DemoDiffusion).
2. **Simulation-verified synthetic demos.** Retargeted demos are run in physics simulation and only the successful ones are kept (as in MimicGen and DemoGen; DemoGen took a DP3 policy from 13% to 88% from a single source demo).
3. **A policy that can see the task.** DP3 with its own simple point encoder, given rendered point clouds that contain the object and the goal, and no robot-state input. Both choices avoid failures the earlier attempt hit (see the [audit](#audit-of-the-earlier-stage-2-attempt-superseded) below).

---

## Contents

- [Pipeline](#pipeline-srcoc)
- [Results](#results)
- [Quickstart](#quickstart)
- [Limitations](#limitations-stated-up-front)
- [Audit of the earlier attempt](#audit-of-the-earlier-stage-2-attempt-superseded)

---

## Pipeline (`src/oc/`)

| Step | File | What it does |
|---|---|---|
| 1. Skill from video | `source_demo.py` | Turns a Stage-1 hand track into an object-relative `Skill` (see below). |
| 2. Simulation | `env.py`, `objects.yaml` | MuJoCo UR5e with a force-controlled parallel jaw, a table, one free object, and a **visible goal pad**. The depth image from the front camera is turned into a point cloud, cropped to the workspace above the table, and sampled to 512 points with farthest-point sampling. |
| 3. Baselines | `replay.py` | **B0** replays the demo at its original coordinates, ignoring the scene. **B1** retargets the skill to the true object and goal pose and replays it open-loop. B1 is given the exact object pose. |
| 4. Synthetic demos | `generate.py` | B1 run at random placements inside the training region. Every step is recorded (rendered cloud, gripper position, commanded action) and **only physically successful episodes are kept**. |
| 5. Policy | `policy.py`, `train.py` | DP3, described below. |
| 6. Evaluation | `evaluate.py` | Closed-loop rollouts with physical success and Wilson 95% intervals. Rows: B0, B1, DP3, and DP3 with the cloud zeroed (sanity check). |

**What the skill extractor takes from each video, and why.** On the four pick-place takes:
- **Positions in the table plane are good:** 3–5 mm per-frame jitter.
- **Height is not:** the camera looks almost straight down, so height comes from camera depth, which jitters 18–36 mm per frame (95th percentile 75–125 mm).
- **Grasp detection under-reads during the carry,** because the fingers are hidden behind the object.

So the skill uses only the in-plane carry path (as via-points), the approach direction, and the carry speed. The carry is found as the pair of hand dwells, inside the main sustained-closure interval, with the largest in-plane displacement between them. Heights come from object geometry. The object and goal positions inferred from the hand are used only to build the skill, never as policy input.

**The DP3 policy:**
- **Inputs:** the 2 most recent rendered clouds.
- **Outputs:** an action chunk of 16 steps, of which the first 8 are executed. Each step is a change in gripper position relative to the current one, the gripper yaw encoded as sin and cos of twice the angle (because the jaw is symmetric under a 180° turn), and an open/close command.
- **Network:** about 2.1 M parameters, a 1D conditional U-Net, a squared-cosine noise schedule, 10-step DDIM sampling, and EMA weights.
- **Training discipline:**
  - Action normalisation is fitted on the training fold only.
  - The checkpoint is chosen by closed-loop success on a separate validation set of placements, not by loss.
  - Robot-state input is available only as an ablation (`--use-state`).
- **Training length matters:** 30k steps (batch 128, about 250 passes over the data) takes about 1 hour on an RTX 2050. At 6k steps the policy had not converged (see results).
- **Translation augmentation (`--shift-aug DX DY`, off by default):** each training sample's whole cloud is shifted by one random in-plane offset. Actions are relative to the gripper, and the gripper, object and goal move together, so the target action stays valid. The aim is to stop the encoder (which reads absolute coordinates) from tying the skill to the part of the table it was trained on. Runs with it get `_shift` in their checkpoint name.

**Placement splits** were fixed before any training (`env.py`):
- `interp`: object and goal inside `TRAIN_REGION` (x −0.18…0.22 m, y 0.42…0.63 m), at placements not used for training.
- `extrap`: object in the outer ring of the reachable table, never seen in training.

---

## Results

### Replay baselines

30 random placements per object, physical success, 95% Wilson interval:

| Skill → | cardbox | flask | can | whitebox |
|---|---|---|---|---|
| B0 placement-blind replay | 0% [0, 11] | 0% [0, 11] | 0% [0, 11] | 0% [0, 11] |
| B1 object-relative, hand-written skill | 100% [89, 100] | 100% [89, 100] | 100% [89, 100] | 100% [89, 100] |
| B1 object-relative, **skill from the human video** | 100% [89, 100] | 100% [89, 100] | 100% [89, 100] | 100% [89, 100] |

- The benchmark rewards only knowing where the object is: replay that ignores the scene grasps empty air.
- B1 is open-loop and is given the true object pose. The learned policy has to recover that pose from its point cloud.

### Synthetic demo generation

One human video per object, 200 placements tried:

| Object | Kept | Steps | Size |
|---|---|---|---|
| cardbox | 200 / 200 | 15,247 | 38 MB |
| flask | 200 / 200 | 14,401 | 35 MB |
| can | 200 / 200 | 32,284 | 78 MB |
| whitebox | 200 / 200 | 26,591 | 66 MB |

Every retargeted demo succeeded. Each object took 2–5 minutes on 12 CPU workers. Can and whitebox episodes are about twice as long because their human carries were slower (`carry_speed`).

### DP3 closed-loop, all four objects

One policy per object, trained on that object's 200 synthetic demos for 30k steps (one seed). Evaluated on 50 fresh placements per set (seed 1000, never used for training or checkpoint selection); physical success, 95% Wilson interval. B0 scores 0% [0, 7] and B1 (*given the true object pose*) 100% [93, 100] on every object and both sets.

| Object | `interp` (unseen placements, training region) | `extrap` (held-out outer ring) | Cloud zeroed (both sets) |
|---|---|---|---|
| flask | **96%** [87, 99] | 24% [14, 37] | 0% |
| whitebox | **76%** [63, 86] | 14% [7, 26] | 0% |
| cardbox | **60%** [46, 72] | 10% [4, 21] | 0% |
| cardbox, `--shift-aug 0.15 0.10` | 58% [44, 71] | **26%** [16, 40] | 0% |
| can | **52%** [39, 65] | 4% [1, 14] | 0% |

Checkpoints and logs: `checkpoints_oc/<obj>_dp3_e200_s0_30k/` (`cardbox_dp3_shift_e200_s0_30k` for the augmented run); each has `eval_<obj>.json` and `train_log.json`.

- **Every policy uses its observation.** Zeroing the cloud takes each one to 0 of 50, in both sets. The earlier attempt failed exactly this check: its zeroed cloud scored the same as the real one.
- **Inside the training region it works to varying degrees,** well above the scene-blind baseline but below B1, which is open-loop and is given the true pose. Flask (a cylinder) is nearly solved; can is hardest. Can's human carry is the slowest (0.06 m/s), giving episodes twice as long as flask's, which may be why, but this has not been tested.
- **It does not yet extrapolate.** On the held-out outer ring it scores 4–26%, for every object. Translation augmentation raised cardbox from 10% to 26% without changing `interp`; the intervals overlap slightly and this is one seed, so it is suggestive, not conclusive.
- **Checkpoint selection is noisy.** The best checkpoint is chosen on 20 validation placements. Can's validation score swung 12 → 9 → 14 → 10 over the last steps, and its best (14/20 = 70%) overstates the 52% measured on 50 test placements.

**Training length (cardbox).** Closed-loop validation success (20 placements, seed 777) during the 30k-step run:

| Step | 5k | 10k | 15k | 20k | 25k | 30k |
|---|---|---|---|---|---|---|
| Validation success | 1/20 | 4/20 | 7/20 | 10/20 | 12/20 | 12/20 |
| Training loss (one batch) | 0.029 | 0.015 | 0.012 | 0.009 | 0.005 | 0.004 |

A first 6k-step run reached only 1/20. Its failures (lifts in 8/20, releases in 2/20, median 252 mm from the goal) and a 19 mm open-loop error on its own training data pointed to under-training rather than missing observations: the goal pad keeps about 30 of 512 points in every cloud.

### Next

| Item | Status |
|---|---|
| Wider-region demos, to fix `extrap` | not started (changes what `extrap` means: a narrower, further-out ring) |
| `--shift-aug` for flask, can and whitebox | not started; only cardbox has it |
| `--use-state` copycat ablation, `--max-eps` demo-count scaling | not started |
| Human-derived vs hand-written skill under DP3 | not started |
| More seeds for the main configuration | not started |

---

## Quickstart

Uses the repo `.venv` (torch 2.6 cu124, mujoco 3.16, pinocchio 4.1). Run from `stage2/src`:

```bash
export MUJOCO_GL=egl
python -m oc.source_demo                                            # -> ../data/oc/skills/<obj>.json
python -m oc.replay --obj cardbox --mode b1 --skill ../data/oc/skills/cardbox.json --n 30
python -m oc.replay --obj cardbox --mode b0 --skill ../data/oc/skills/cardbox.json --n 30
python -m oc.generate --n 200 --workers 12                          # -> ../data/oc/demos/
python -m oc.train --obj cardbox --steps 30000 --val-every 5000     # -> ../checkpoints_oc/<run>/best.pt (~1 h)
python -m oc.train --obj cardbox --steps 30000 --val-every 5000 --shift-aug 0.15 0.10   # translation augmentation
python -m oc.evaluate --obj cardbox --ckpt ../checkpoints_oc/<run>/best.pt --ablations --video   # ~20 min
```

`--video` writes an mp4 when `imageio[ffmpeg]` is installed, and falls back to a GIF otherwise.

Tests (run from the repo root):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl python -m pytest stage2/tests/test_oc_env.py stage2/tests/test_oc_policy.py -q
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` stops pytest from loading the ROS Humble plugins (`launch_testing`), which fail to import in this venv.

---

## Limitations (stated up front)

- **Simulation only.** Objects are primitives sized from the reconstructed scenes. The can and whitebox dimensions are placeholders in `objects.yaml` until they are measured.
- **Fixed gripper orientation.** The gripper always grasps top-down and only yaw varies. The human's wrist orientation (Stage-1 rotation error is about 9°) is not transferred.
- **No exact table frame.** Without the raw videos (and their ArUco tags), the up direction is assumed to be the camera's axis and heights come from object geometry. With the videos, `stage1/src/table_mask.py::table_frame` would give the exact frame.
- **Small human contribution so far.** The human contributes path shape, approach direction and timing. A hand-written skill also scores 100% under B1, so the value of the human demo must be shown with ablations, not assumed.
- **Weak extrapolation.** 4–26% on the held-out outer ring across all objects. The translation augmentation shifts the object and goal together, so it does not vary the object-to-goal offset, and it was only tried on cardbox.
- **One seed.** All DP3 numbers come from a single training seed, and checkpoints are chosen on 20 validation placements, so differences of 10–20 points between objects should not be over-read.

---

## Audit of the earlier Stage 2 attempt (superseded)

The first attempt (`src/*.py`, `src/models/`, `checkpoints*/`) is kept for reference. Its reported numbers **do not show that a policy was learned**:

| Issue | Where | Consequence |
|---|---|---|
| Closed-loop sims fed **uniform random noise** as the point cloud | `sim_rollout.py:361`, `sim_pick_place.py:248` | The policy was blind during rollout. The reported "100% success" was the IK solve rate, not task success. |
| The observation cloud was synthesised from the **hand's own joints** | `build_hand_episodes.py:462` | The policy never saw the object or goal. The repo's own ablation shows a zeroed cloud gives the same error (16.43 vs 16.33 mm), and all four models (DP3, ACT, CFM, MLP) tie a constant-velocity extrapolation. This is the "copycat" failure. |
| `obj_token` is the TCP pose at the **future** grasp frame | `dataset.py:211-216` | The answer is leaked into the input, so the "object-conditioned" results are invalid. |
| 178 "episodes" are fragments of 28 clips, split by fragment | `dataset.py::split_by_episode` | Train and validation leak into each other. Only 4 clips are actually pick-and-place. |
| The synthetic place target was never observable, and rotation was constant within each episode | `synth_episodes.py` | The task was unsolvable from observation, and "0.00° rotation error" was trivially true. |
| Smaller issues | | Normalisation statistics included validation data, augmentation was applied to validation, checkpoints were chosen on diffusion loss, and the reported "RMSE" was actually mean Euclidean error. |

The old README's benchmark tables (Constant Predictor 84.6 mm, DP3 78.6 mm, "100% MuJoCo rollout", `side_by_side_results.md`) should not be cited.
