# Monocular depth, and whether it is good enough

**Question.** Can Depth Anything 3 replace a depth sensor for our purposes?

**Result.** Yes, for object pose. The same tabletop fit scores 11.6 mm ADD-S on DA3 depth and
11.7 mm on real RealSense depth. The scale has to be corrected, and after that the two are
indistinguishable.

**Why this matters.** It removes the depth sensor from the capture requirement, which is what makes
a phone on a tripod a viable rig at all.

**Practical note.** `DA3.from_pretrained` by hub id stalls on this machine's Xet backend despite
the weights sitting in `stage1/models/da3`; it now loads from the local directory in 6.7 s. The
module also had no entry point, so running it produced nothing at all.

**Scripts.** `da3_depth.py`, `depth_backends.py`
