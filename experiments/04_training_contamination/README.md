# Training-set contamination

**Question.** Our first HO-3D numbers looked excellent. Were they real?

**Result.** No. WiLoR scores 2.0 mm on HO-3D, which is in its own training mix of fourteen
datasets, against 7.2 mm on HO-Cap, which is in neither its nor HaMeR's. That is a 3.6x inflation
from contamination alone.

**Consequence for the whole project.** HO-Cap became the benchmark and every headline number is
quoted on it. It also rules out training an occlusion prior on HOT3D or ARCTIC, since both sit
inside WiLoR's training mix and would reintroduce exactly this.

**Scripts.** `eval_ho3d.py`, `eval_hocap.py`, `viz_eval.py`
