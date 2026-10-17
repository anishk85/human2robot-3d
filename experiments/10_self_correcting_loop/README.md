# The self-correcting loop

**Question.** Run the same tracker on the human demo and the robot attempt, difference the two
trajectories, and the tracker's mistakes should cancel. Do they?

**The theory, which is short.** Write the error as a reproducible part plus an independent part and
let `f` be the reproducible share. The loop settles at `sigma * sqrt(2(1-f)/(2-k))` against an
open-loop `sigma`, so it helps only when **f > 0.5** and gains `1/sqrt(2(1-f))`. Below that it is
subtracting two independent errors and lands sqrt(2) *worse* than doing nothing.

**Measured, two human videos.** Position replicates: f = +0.89 and +0.93 across two hands, and
differencing takes 109 mm to 32 mm. Rotation does not: +0.48 and **-0.04**, and on the left hand
differencing makes it worse. The loop cannot fix rotation, which is our bottleneck.

**Per axis.** In the camera frame all six axes replicate at 0.80 to 0.95, and the axis carrying
almost all the error, depth, is the most reproducible of all. In the object's own frame the numbers
do not replicate across hands. So the bias is a property of viewing geometry, and the loop should
weight by **camera axis**, not object axis.

**The decisive test: does it survive the embodiment swap?** Everything above used two *human*
videos. Phantom gives the controlled version, same scene and ground truth with the hand replaced by
a gripper. Over 96 paired object fits:

| group | n | error | differenced | f |
|---|---|---|---|---|
| hand covering the object | 24 | 152 mm | 46 mm | **+0.92** |
| hand within 50 px | 48 | 165 mm | 36 mm | +0.96 |
| hand within 150 px | 90 | 182 mm | 27 mm | +0.98 |

It survives. f falls from 0.98 where the images are nearly identical to 0.92 where the hand is on
the object, which is the appearance change doing what one would expect, and 0.92 still implies about
2.5x improvement.

**What differencing cannot remove.** Where the hand covers the object the swap introduces a
systematic **+36.7 mm** depth offset. A systematic difference *between* the two videos is exactly
what differencing leaves behind, so it is the loop's floor on the object it most cares about. It is
reproducible and could be calibrated out once. It is also a property of our inpainting rather than
of a real arm, so treat it as an order of magnitude, not a constant.

**Two gating bugs, both mine, that made earlier runs measure the wrong subset.** A 400 pixel minimum
mask size excludes an object exactly when a hand covers it. Lowering it was not enough, because a
fixed pixel count applied after resizing meant that at scale 0.55 a 120 pixel gate acted as a 400
pixel one. The decisive group held three rows before the fix and twenty-four after.

**Scripts.** `shared_bias.py`, `per_axis_bias.py`, `correction_loop.py`, `loop_appearance_test.py`,
`loop_appearance_split.py`, `plot_shared_bias.py`, `plot_per_axis.py`, `plot_embodiment_swap.py`
