# Object 6D pose

**Question.** Can we track the manipulated object's pose well enough to use it?

**First attempt, and why it failed.** PCA alignment plus ICP gave 194 mm ADD at 129 degrees with a
4 mm ICP residual. Not a contradiction: HO-Cap's camera looks almost straight down, so the visible
cloud is a nearly flat patch whose third principal axis is ill-conditioned, and ICP slides the mesh
anywhere the surface locally matches.

**The fix.** Use what that view does constrain. A RANSAC table plane removes two rotational degrees
of freedom, leaving yaw; the projected silhouette ranks yaw, which ICP on a flat patch cannot see.
ICP refines only the best few candidates and is discarded when it worsens the outline.

**The second failure was the metric, not the method.** All four objects are 180 degree symmetric
about all three axes: rotating the mesh onto itself moves the surface only 2.2 to 3.7% of its
diagonal. There is no unique correct rotation, so ADD was inventing an error. Rescored with ADD-S,
which the pose literature uses for exactly this: **11.6 mm, 96% under 20 mm**.

This is the PA-MPJPE lesson inverted. There a standard metric hid a real error; here one invented
an error that was not there. Both come from a metric quotienting out something the task does or
does not care about.

**Caveat.** Segmentation and mesh are ground truth here, so this isolates the pose stage. A
deployed system needs SAM and an image-to-3D prior in front of it and their errors add.

**Scripts.** `object_pose.py`, `object_fit.py`, `symmetry_check.py`, `check_obj_gt.py`,
`viz_object_pose.py`
