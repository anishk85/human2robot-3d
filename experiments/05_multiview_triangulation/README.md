# Multi-view triangulation

**Question.** How much does a second camera buy, and what breaks when you add one?

**Result.** DLT triangulation across calibrated views, with an epipolar consistency guard.

**The bug that justifies the guard.** Per-view argmax picks the most confident detection in each
camera independently. At `imgsz=1280` the detector found spurious hands, different cameras locked
onto different instances, and an 11 mm error silently became 122 mm. The guard rejects pairs whose
epipolar residual is too large.

**Camera conventions are not portable.** HO-3D needs a y/z flip that HO-Cap does not; applying the
wrong one gives 138.5 px reprojection error instead of 0.77.

**Scripts.** `multiview.py`, `eval_multiview.py`, `check_extrinsics.py`
