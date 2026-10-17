# The virtual TCP

**Question.** What single abstraction can a bare hand and a parallel-jaw gripper both express?

**Definition.** Position at the thumb-index midpoint; rotation as a 6D Gram-Schmidt frame from the
MCP knuckles; aperture as thumb-index distance over palm width, which is scale free; and a grasp
flag.

**Result on HO-Cap.** TCP position 11.0 mm, rotation 10.1 degrees, aperture 0.174, joints 11.9 mm.
Targets were roughly 5 mm, 5 degrees, 0.05, so position is close and rotation is not.

**Things that failed and why.** A pinch-only aperture is blind to a power grasp, so closure became
`max(pinch, curl)`. A fixed closure threshold never fired across clips with different hand sizes,
so it became per-clip hysteresis. A velocity filter took three attempts: a fixed metric limit threw
away 26 of 73 frames, a robust threshold sat below the noise floor and did nothing, and only an
image-plane lateral test worked.

**Overturned.** The claim that the TCP uses the least reliable landmarks is wrong; thumb_tip is the
*most* stable landmark at 14% CV, and ring and middle tips are the bad ones.

**Scripts.** `tcp.py`, `tcp_frames.py`, `eval_tcp.py`, `pose_quality.py`
