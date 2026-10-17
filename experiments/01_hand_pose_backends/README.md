# Hand pose backends

**Question.** Which hand reconstructor should stage 1 be built on, and how good is it really?

**What was tried, in order.** MediaPipe Tasks (the 1.0.1 API removed `mp.solutions`, so this was
rewritten); detect-then-crop-then-redetect for hands occupying under 2% of frame; WiLoR's YOLO-pose
detector alone; the full WiLoR ViT-H MANO regressor; then HaMeR under identical crops.

**Result.** WiLoR and HaMeR are statistically tied: PA-MPJPE 6.3 vs 6.6 mm, TCP rotation after PnP
10.9 vs 10.0 degrees, on the same 30 frames through the same detector. WiLoR replaced MediaPipe
because jitter fell 3.3x and 2.4x on the two hardest clips.

**The finding that matters more than the ranking.** PA-MPJPE Procrustes-aligns before measuring,
which removes rotation. A model can therefore score 6.6 mm, near state of the art, while the TCP
orientation derived from it is 27 degrees wrong. This holds for both models, so it is a property of
the model class rather than of one network, and nobody in the 2026 set reports TCP rotation.

**Bugs worth remembering.** WiLoR models the right hand only; left hands need mirroring in and out,
and getting this wrong is silent because it produces a plausible wrong hand (32.9 mm -> 7.2 mm when
fixed). At `imgsz=1280` the detector invents hands on background ornaments.

**Scripts.** `hand_backends.py`, `wilor_full.py`, `hamer_full.py`, `eval_hamer_vs_wilor.py`,
`pose_quality.py`, `viz_hocap_hands.py`, `viz_hocap_separate.py`
