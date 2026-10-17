# Phantom: erase the hand, draw the gripper

**Question.** Can we make a human demonstration look like a robot one, so a policy trains and
deploys on the same distribution?

**What was tried.** `cv2.inpaint` first, which diffuses colour inward from a hole edge; designed for
scratches, on a whole arm it smeared grey and ate part of the object. Replaced with E2FGVI, which
borrows pixels from frames where the arm was elsewhere and so reconstructs what was really behind
the hand. The repo was cloned rather than reimplemented.

**Result.** The full chain works: WiLoR mesh, crop correction and PnP placement, MANO mesh mask with
forearm extension, E2FGVI inpainting, parallel jaws drawn at the virtual TCP opened to the measured
aperture. The hand goes, the manipulated object survives, and the table behind the hand is
reconstructed.

**Known failure.** `extend_to_arm` grows a short cone from the wrist and does not reach the frame
edge, so the subject's sleeve stays in the picture. A policy trained on these frames would still see
a human arm.

**Compatibility work.** mmcv 1.x is unavailable, so `ConvModule`, `constant_init`,
`load_checkpoint` and modulated deformable convolution are stubbed, the last via
`torchvision.ops.deform_conv2d`, which is a true equivalent. The focal transformer needs input
padded to multiples of 60 by 108, not 8; the released code mirror-pads and crops back.

**Scripts.** `video_inpaint.py`, `phantom_overlay.py`, `phantom_e2e.py`, `inpaint.py`
