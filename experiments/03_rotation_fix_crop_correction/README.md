# Crop correction, and where the rotation error actually lives

**Question.** TCP rotation sat near 24 degrees. Where does it come from and what removes it?

**The idea.** A network sees a square crop and is trained on centred crops. A hand away from the
principal point is viewed along a slanted ray, so the network reports the pose the hand would have
if it were centred. The correction is the rotation taking the optical axis onto the crop's viewing
ray. The literature calls this crop-induced distortion or perspective coupling.

**Progression.** 24.4 degrees with WiLoR's weak-perspective camera, 15.8 with confidence-filtered
PnP, 10.9 with PnP over all keypoints, 10.5 hybrid, **9.2 with crop correction**. The floor with
ground-truth 2D and ground-truth shape is 0.5 degrees, so nearly all of what remains is input error.

**Decomposition.** Removing a mean rotation bias takes 9.2 to 8.7, so the bias is state-dependent
rather than global. Correlation with crop offset falls from +0.40 raw to +0.18 corrected. After
correction the residual splits almost evenly: 6.0 degrees in-plane, 6.4 degrees out-of-plane tilt.
Tilt is weakly observed from one view, which is why a second view is the remaining route.

**Scripts.** `crop_correction.py`, `error_decomposition.py`, `pnp_pose.py`
