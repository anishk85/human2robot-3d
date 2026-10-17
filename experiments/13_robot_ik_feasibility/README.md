# UR5e replay and IK feasibility

**Question.** Can a UR5e actually execute the trajectories stage 1 produces?

**Setup.** Pinocchio for the model, MuJoCo as the plant, damped least-squares IK, copied from the
existing MPC workspace.

**Result**, over 9 demonstrations and 793 waypoints: full 6-DoF tracking succeeds on 82.4% of
waypoints with 21.4 elbow-branch flips; position-only tracking succeeds on 96.5% with 0.6 flips.

**Reading.** The orientation requirement is what makes trajectories infeasible, not reach. That is
the same axis where our estimate is weakest at 9.2 degrees, so the two problems compound.

**Scripts.** `robot/replay_demo.py`, `robot/feasibility_study.py`, `export_trajectory.py`
