# Our own recordings

**Source.** Three iPhone 16 clips, 4K30 HEVC, in `proj_dataset_testing/`. 2587 and 2589 show a
180 mm ArUco tag on a laptop screen; 2586 shows none.

**Calibration with no rig.** The phone writes no focal length, so it is recovered from the tag: a
square's two pairs of parallel edges meet at two vanishing points, and because the edges are
perpendicular in the world, `f^2 = -(v1 - c).(v2 - c)` with the principal point at the image centre.

| clip | tag found | camera | focal | tag distance |
|---|---|---|---|---|
| IMG_2586 | 0/40 | - | - | no tag in frame |
| IMG_2587 | 33/40 | **locked**, 1.5 px sd | 3334 px | 182.0 cm |
| IMG_2589 | 29/40 | **moved**, 69 px travel | 3299 px | 182.5 cm |

The two clips agree on focal to 1% and on tag distance to 5 mm. This gives **metric scale**, which
breaks the z/f coupling that limited every monocular estimate in the project.

**Pipeline on this footage.** 86% hand reconstruction on 2587, bone-length CV 1.2%, aperture
spanning 0.00 to 1.00.

**Open question.** Palm width comes out at 67 mm, stable to 1 mm across both clips, against MANO's
roughly 80 mm. Stable means systematic, not noise. Measuring the real index-to-pinky knuckle width
resolves whether this is the subject's hand or a model bias, and it scales every metric number.

**Gotchas.** `cv2.VideoCapture` ignores the container's `rotate=90` tag that ffmpeg honours, so
WiLoR was being fed sideways hands; fixing it improved TCP step from 72 to 48 mm median. The die's
pip pattern produces false ArUco detections of 1 to 3 thousand pixels against the real tag's 110
thousand, so an area filter is needed.

**Scripts.** `own_calib.py`, `own_pipeline.py`
