# Stage 2: racing the representations

**Question.** `design_space.md` lists six candidate representations and recommends racing rather
than picking. Which one should the policy be given?

**Protocol.** Same policy capacity, optimiser, epochs and action space for every candidate, so the
only variable is what the policy sees. The action is the TCP's motion over five samples expressed in
the current TCP frame, which is what makes it transferable: a robot knows its own gripper frame, not
the human's camera. Two controls: a **constant predictor** that ignores the observation, since
trajectories are smooth enough that a policy can score well having learned nothing, and a
**camera-frame cloud** that should fail, to show the protocol detects failure.

**Held-out viewpoint.** Train on two cameras, test on a third.

| representation | position | rotation | vs constant |
|---|---|---|---|
| constant predictor | 108.3 mm | - | - |
| **B object poses in TCP frame** | **43.3 mm** | **8.1 deg** | **-60%** |
| **E hand keypoints in TCP frame** | **48.8 mm** | **8.8 deg** | **-55%** |
| C contact-patch graph | 107.3 mm | 20.7 deg | 0% |
| F TCP cloud + gripper substituted | 124.8 mm | 23.1 deg | +15% |
| A TCP cloud, hand removed | 129.8 mm | 23.2 deg | +20% |
| camera-frame cloud (control) | 226.4 mm | 39.5 deg | +109% |

The control fails as designed, twice as bad as the mean, which makes the wins credible.

**The surprise.** Candidate A, the one `design_space.md` treats as the baseline to beat, loses to a
constant predictor. It is expressed in the TCP frame and should inherit the same invariance, so the
failure is the encoder: a 3-layer PointNet with max-pooling cannot exploit the canonical frame. That
is a statement about this encoder, not a verdict on point clouds, and it is the first thing to fix.
Candidate F is uninformative here by construction, since in a TCP-attached frame the gripper surface
is identical every frame and adds a constant.

**Held-out demonstration: not answerable.** Every candidate loses, and the two viewpoint winners
lose hardest. A deliberately optimistic random-frame split separates the explanations: there E
reaches 99.0 mm and B 101.8 against a 115.8 baseline, so the representations do carry signal. What
is missing is demonstrations. Leave-one-sequence-out over four sequences trains on three.

**More HO-Cap does not fix it.** All 12979 labels are in `subject_1`; subjects 2 to 9 are pose-file
stubs with no imagery.

**Scripts.** `stage2_dataset.py`, `stage2_bakeoff.py`, `plot_stage2.py`
