# Is an occlusion prior worth building?

**Question.** The pipeline proposed training a pose prior on HOT3D and ARCTIC to fill frames the
hand covers. Both are gated, and both sit in WiLoR's training mix. What would the prior be worth?

**Result.** Very little. Hand occlusion is rare: in 20231025_170231 the median object is 0% covered
and only 5.1% of object-frames exceed 30%; 20231025_170105 has four such frames in total; and
20231025_165502 has none at all.

**The bar a learned prior must clear**, on gaps measured in samples of five frames:

| gap | hold still | constant velocity |
|---|---|---|
| 1 | 23 mm | **13 mm** |
| 2 | 56 mm | **39 mm** |
| 3-4 | **70 mm** | 65 mm |
| 5-8 | **76 mm** | 136 mm |
| 9+ | **61 mm** | 285 mm |

Constant velocity wins for two samples then diverges badly: extrapolating a hand-held object past
about a third of a second is worse than assuming it never moved. Switching between the two by gap
length is the honest baseline.

**Verdict.** Lowest-return box in the pipeline. Deprioritised.

**Scripts.** `occlusion_study.py`
