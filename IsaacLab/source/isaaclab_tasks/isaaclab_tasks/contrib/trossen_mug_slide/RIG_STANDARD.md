# Trossen rig standard

Marco's ruling, 2026-11-16, after the slow lift ran on the real arm: "controlled and smooth, not jerky, slow and
controlled ... this should be the standard now." Every policy that goes to the Trossen arm is trained and deployed
this way. Applies to every task whose actuation comes from `trossen_sim2real_cfg._apply_actuation_dr` (tree, lift
plant) and to any task added later. Task lineup (2026-11-16): slide is cut; the tree is the focus; a cutting board
replaces the dish in the rack task.

## The standard in five rules

1. **Command limiter in training and at deploy, same numbers.** Arm joints only, gripper exempt:
   velocity cap 0.5 rad/s, acceleration cap 1.0 rad/s², lead clamp 0.3 rad.
2. **The deployed policy never observes measured joint velocity.** Teachers may keep privileged inputs (velocity,
   pad contact, object pose); what runs on the arm is a state student on joint positions, the goal and its own
   last action, with a 5-step history.
3. **Identified plant, goal time 3.** `S2R_PLANT=firmware` (default): the controller's 1/N-per-period move law with
   N = 3, gravity compensation, the identified gains. Deploy with `--goal_time_periods 3`.
4. **Train from scratch under the limiter**, not fine-tuned from a fast policy. Episodes long enough for the slow
   motion (10 s for lift and reach). No live viewer during training.
5. **Gate on a from-home sim eval under the limiter before the arm**, not on the training `success_rate`.

## 1. The command limiter

What it is: about fifteen lines that sit between the policy and the arm and reshape the commanded setpoint every
control step (1/30 s). It is not a controller setting; the Trossen controller only receives smoother setpoints.

Per step, per arm joint:

- the setpoint moves toward the policy's target by at most `vel_cap x dt` (0.5 x 1/30 = 0.0167 rad);
- that move differs from the joint's measured motion over the last step by at most `acc_cap x dt²`
  (1.0 x (1/30)² = 0.0011 rad), so speed ramps up and down and a reversal slows, stops and comes back;
- the setpoint never leads the measured joint by more than 0.3 rad.

Why: an RL policy's raw targets can jump every step. Sent as-is, the real wrist rings (about 3 Hz, about 30 mrad) on
fast command reversals, which no sim setting has reproduced, so a policy cannot learn to avoid it. The limiter bounds
what the arm receives regardless of the policy. Inside training, the policy learns a strategy that works at that pace.

Where:

| Side | Code | Switch |
|---|---|---|
| Training | `FirmwareJointPositionAction._limit_command` in `trossen_mug_slide/mdp.py`; wired by `trossen_sim2real_cfg._firmware(..., arm=True)` | env vars `S2R_CMD_VEL_CAP=0.5 S2R_CMD_ACC_CAP=1.0` (0 = off) |
| Rig | `Arm.command` in `~/trossen/slide_student/deploy_slide_student.py` | `--vel_cap 0.5,0.5,0.5,0.5,0.5,0.5,<gripper> --acc_cap 1.0` |

The deploy acceleration cap is **off unless `--acc_cap` is passed**.

A target that stands still is overrun by this law: the acceleration bound is on the difference from the joint's
measured motion and the setpoint only slows once the target is within one step's reach, so it arrives at speed and
turns around behind the target. `scripts/probes/probe_limiter_speed.py --joint J --delta D` measures the overrun of a
step target and how long the joint takes to stay on it.

`S2R_CMD_BRAKE=1` (training side only; off by default; `Arm.command` on the rig has no such law) replaces it with a
point-to-point profile under the same two caps: the setpoint's move changes by at most `acc_cap x dt²` per step
relative to its own last move, and is never larger than the move from which slowing at that rate still ends on the
target. `probe_limiter_speed.py --check` passes on it and fails on the default law. A policy trained with it needs the
same law in the rig loop, and it has never been run on the arm.

Industry analogues: libfranka ships `limitRate` (velocity, acceleration and jerk limits on streamed commands);
Ruckig is an open-source jerk-limited trajectory generator. Replacing the deploy side with Ruckig is a planned upgrade.

## 1b. Gripper and grasp geometry

- **Gripper force.** WidowX AI spec: max gripping force 100 N. The vendor sim gripper is a 1000 N/m spring to a fully
  closed target and presses only kp x opening, too weak to hold the board. `apply_rig_gripper(cfg)`
  (trossen_sim2real_cfg.py) makes it a position drive (`S2R_GRIP_STIFFNESS`, critically damped) with a force limit
  (`S2R_GRIP_FORCE_N`). A pad then presses a held object with the smaller of the limit and the stiffness times the
  distance its carriage stopped short of the closed target, so the limit is the squeeze only where the stiffness is
  high enough for the object's width; `scripts/probes/probe_grip_force_range.py --task tree` (or `board`) measures
  which of the two sets it, world by world, and `--limit_binds` requires the limit. On the rig the gripper reports its
  effort at the driver's limit whenever it holds an object (`to_rig/sysid/probe_gripper_hold_effort.py`, from the
  recorded trials), so there the limit sets the squeeze; what one pad presses with is not measured.
  `S2R_GRIP_FORCE_RANGE_N="<low>,<high>"` draws the limit per episode (`mdp.randomize_grip_force`); it is off by
  default and no policy has been trained with it.
- **The TCP is the fingers' root.** `EE_TCP_OFFSET` (link_6 + 0.087 m) sits at the palm face; the fingers' collision
  hulls run from 0.0865 to 0.156 m (the fingertips, the vendor ee_gripper_link). A reach target that puts the TCP
  below an edge drives the palm into it. Reach targets hold the TCP just above the rim or edge so the fingers reach
  down both faces: the mug's reach circle is 1 cm above the rim; the board's line is 2 cm above its top edge.
- **Deeper pinch.** The authored mug pre-grasp left the finger roots 6 cm above the rim (fingertip pinch). The
  standard lift and hang start from it lowered 4 cm straight down the wall (`S2R_LIFT_GRASP_DEPTH`, poses solved on
  the vendor model): finger roots 2.3 cm above the rim, the palm clear, 128/128 clamps at 50 N.

## 2. What the deployed policy observes

| Input | Teacher | Deployed student |
|---|---|---|
| Joint positions (relative to default) | yes | yes, 5-step history |
| Goal command | yes | yes (fixed) |
| Own last action | yes | yes |
| Measured joint velocity | allowed | **no** |
| Pad contact forces | allowed | no (no sensor on the rig) |
| Object pose | allowed | no (no tracker; object on its taped mark) |

The rig runtime (`scripts/deploy/vision_student_runtime.py`) builds exactly `joint_pos`, `target_object_position`,
`actions` (and `joint_vel`, which the standard does not use). The exporter's contract check proves the runtime
reproduces the sim policy step by step (tolerance 1e-3).

## 3. Procedure (lift as the worked example; single-line commands)

Common environment for every Isaac step on TOTL:

```
export OMNI_KIT_ACCEPT_EULA=YES VIRTUAL_ENV=$HOME/Documents/code/icra2027/.venv TROSSEN_RAILS=1 PXR_WORK_THREAD_LIMIT=1 ICF_MAX_RIGID_CONTACT=1024 S2R_CMD_VEL_CAP=0.5 S2R_CMD_ACC_CAP=1.0
```

Teacher, from scratch (about 3.5 s per iteration at 2048 envs without the viewer):

```
cd ~/Documents/code/IsaacLab && S2R_LIFT_ANNEAL=100,700 ./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl --task IsaacContrib-Lift-Mug-Trossen-Plant-v0 --num_envs 2048 --seed 42 --max_iterations 1000 --solver icf-adaptive physics=newton --run_name <name> --logger wandb --log_project_name hardware-experiments env.episode_length_s=10.0 < /dev/null
```

Student distillation, export (with contract check) and from-home eval run unattended after the teacher:
`scripts/experiments/trossen_lift_rig_standard_after_teacher.sh <teacher unit> <teacher run name> <log dir> <export name>` (900 distillation iterations: 300 left the first student underfit).

Eval gate (from home, limiter on, real score on the mug):

```
cd ~/Documents/code/IsaacLab && ./isaaclab.sh -p scripts/probes/probe_lift_rig_conditions.py --task IsaacContrib-Lift-Mug-Trossen-Plant-Distill-Play-v0 --checkpoint <student model.pt> --solver icf-adaptive --dump_traj <out.csv> physics=newton env.episode_length_s=10.0 < /dev/null
```

Deploy (hand on the e-stop, object on its mark):

```
cd ~/trossen && uv run python slide_student/deploy_slide_student.py --export ~/Documents/code/to_rig/<export> --goal_time_periods 3 --vel_cap 0.5,0.5,0.5,0.5,0.5,0.5,1.0 --acc_cap 1.0 --gripper policy --seconds 10 --note "<note>"
```

Practicalities: launch long jobs with `systemd-run --user --unit=<name> --collect`; launch Isaac with `< /dev/null`;
remove stale `/dev/shm/sem.carb*` files of dead processes if Kit hangs at start; W&B clips appear under the media key
`video` (search `video` in the workspace).

## 4. Evidence

| Claim | Measurement | Source |
|---|---|---|
| Velocity input causes the closed-loop wobble | Reach at the same 0.5 cap: direction changes per joint [0,2,13,16,9,20] with velocity input, [0,0,1,6,0,4] without | rig trials 2026-10-26 17:41 vs 17:45 |
| Acceleration-limited commands remove the shake | Fingertip shake 7.15 mm RMS (run 7, velocity input, cap 1.0) vs 1.06 mm (run 8, no velocity input, cap 0.5 + acc 1.0); more than one factor differs | rig trials 2026-10-26 |
| Identified plant with gravity compensation fixes aim | Final fingertip error 36.5 mm (09-11 policy) vs 2.6-6 mm | rig, 2026-10-26 |
| A fast policy cannot be slowed at deploy | Lift trained without the limiter: 128/128 from home unlimited, 0/128 under 0.5/1.0, 0/128 at a 2.0 rad/s cap; on the rig at a 3.0 cap it swept the mug off its mark | sim 2026-11-16 (`runlogs/lift_2026-11-16`), rig trial 13:02 |
| Training under the limiter works | Lift teacher from scratch under the limiter: 128/128 from home, liftoff 2.3 s, goal error 6 mm, joints at most 0.49 rad/s | sim eval of `2026-11-16_13-54-12_...slow-v0.5a1-scratch-s42/model_750` |
| The slow policy runs smoothly on the arm | Student r1: smooth slow approach, wall pinched (carriage 2.7 mm), mug lifted; dropped when the student opened the gripper at 4.6 s | rig trial 2026-11-16 14:54:39 |

## 5. Open issues (lift, 2026-11-16)

- **Sway.** The teacher grasps the rim at a different spot than the authored pre-grasp and swings base and wrist
  out and back during the carry (base 0.43 rad, wrist roll 0.90 rad from home; the grasp needs 0.04 and 0). The
  student and the real arm reproduce it (rig: 0.49, 0.70). Cause: nothing charges unnecessary motion (the speed
  charge starts at 1 rad/s, above what the limiter allows; action penalty -0.001). Candidate fix: charge all arm
  joint speed (`S2R_LIFT_SPEED_SLOW=0`, small weight).
- **Grasp depth.** The fingertip pads close on the very top of the rim (authored pre-grasp: pad frames 6 cm above
  the rim). Candidate fix: lower the pre-grasp 2-3 cm along the wall (poses solved on the vendor model).
- **Student lets go.** The teacher keeps the gripper closed for the whole episode; the first student (imitation loss
  0.27) holds in 34/128 sim episodes and opened at height on the rig. Longer distillation in progress.
- **Mug tilt.** About 55° at the goal: a one-sided rim pinch hangs the mug off its center of mass.
- **Grip force unmeasured** on the rig (sim pinch 4-7.5 N per pad).
- **`success_rate` is too strict** for slow policies during the curriculum (full delivery only); use the from-home eval.

## 6. To bring every task onto the standard

| Task | Limiter plumbing | Deployed policy without velocity | Status |
|---|---|---|---|
| Reach | yes (env vars) | yes (`S2R_REACH_NO_VEL=1`) | run 8 had the limiter at deploy only; retrain with it in training, 10 s episodes |
| Lift (plant) | yes | yes (state student) | in progress |
| Slide | yes | **no**: student group has `joint_vel` | **cut** (Marco, 2026-11-16) |
| Tree (focus) | yes | **no**: student group has `joint_vel` (`trossen_mug_tree/trossen_sim2real_cfg.py`) | teacher trains with the tree free (section 7); no student yet |
| Rack (cutting board replaces the dish) | **no** shared sim2real config | n/a | teacher trains with the rack and the board free, on the firmware plant and the limiter (section 7); no student yet |

## 7. Board and tree with every body free (2026-12-10)

The cutting board, the dish rack, the mug and the tree are free rigid bodies. Both tasks train as teachers on
fixed-step ICF (1/450 s) from one launcher and are judged by one evaluation script; their rig students are section 8.

| | Board out of the rack | Mug onto the tree |
|---|---|---|
| Task id | `IsaacContrib-BoardPick-Trossen-v0` | `IsaacContrib-MugHang-Trossen-Std-v0` (`-Outcome-v0`: the same task on the outcome reward, below) |
| Config | `trossen_plate_rack/trossen_plate_rack_env_cfg.py` | `trossen_mug_tree/trossen_sim2real_cfg.py` (`TrossenMugHangStdEnvCfg`) |
| Rewards | `trossen_mug_lift/standard_rewards.py` | the same, and `trossen_mug_tree/standard_hang.py` |
| Recorded starts | `trossen_plate_rack/data/board_held_starts.json` | `trossen_mug_tree/data/hang_held_starts.json` |
| Episode starts | the pre-grasp, walked back to home as the policy succeeds (`grow_approach`) | the upper part of the line from the handover pose (fingertips above the rim) toward the pre-grasp, not following the mug's placement, action anchor the nominal pre-grasp; the move from home to the handover pose is scripted, in free space (a hover, then down), and the policy starts there as at an episode start |
| After success | holds the board at the goal | lets go and returns the arm to home |

Train, from scratch (detached; the log goes to `../runlogs/rig_standard`; refuses to start beside another run):

```
TASK=board scripts/experiments/trossen_rig_standard.sh
```

```
TASK=tree scripts/experiments/trossen_rig_standard.sh
```

The tree on the outcome reward (`trossen_mug_tree/hang_outcome.py`, `trossen_hang_outcome_cfg.py`): same scene,
observations, actions, starts and terminations as `TASK=tree`; only the reward and the learner's noise differ. One
run (r36) trained on its first form, a single payment for the hang and the arm home together, and did not learn the
task. One run (r37) trained on the two-part form without the hold time and the share for staying at home; no policy
has been trained on the form below.

```
TASK=tree-outcome scripts/experiments/trossen_rig_standard.sh
```

- **Outcome.** The return is paid in two parts, each once. The hang: a share of it (`S2R_OUTCOME_HANG_SHARE`, half)
  on the step the mug has hung for its hold time with the hand open. The way home: the rest, with the mug still
  hanging, itself in two halves (`S2R_OUTCOME_HOME_STAY_SHARE`). Coming: a step pays the share of the way (from
  where the arm stood at the hang to the home tolerance) it has come beyond the farthest it had come before, so a
  retreat and a second approach earn nothing twice. Staying: paid on the step the arm has been kept inside the home
  tolerance for the hold time (`S2R_OUTCOME_HOME_HOLD_STEPS`), which completes the task; the episode goes on and
  pays nothing more. The arm's distance from home is everywhere the farthest it has been over that hold time, so
  an arm that swings through home and rests elsewhere is paid for where it rests and not for staying. (r37 trained
  with both off: the distance of the step itself, nothing for staying. Its arm touched home and settled 0.6 rad
  away.)
  A single payment for the whole task leaves a hang short of home worth nothing to the learner once its critic has
  learned the guidance potential (potential-based shaping is equivalent to initialising the value function, Wiewiora
  2003), so the hang is unlearned before the return home is found.
- **Curves.** `Curriculum/task_success`: episodes from the table that hang the mug. `Curriculum/task_done`: episodes
  from the table that hang it and bring the arm home. `Metrics/way_home`: share of the way home paid. Both
  `Metrics/hang_success` and `Metrics/task_done` also count the recorded mid-task starts.
- **Constraints.** A handle arriving faster than its distance from the branch allows, a force on the tree above its
  allowance from the mug or the arm, and a tree moved faster than its allowance each take a share of that payment
  for every control step they last, in proportion to the excess (the termination-probability form of constraints,
  kept as a running product over the episode instead of ending it). A floor is paid for any hang. A constraint can
  therefore never cost more than the hang is worth, and none of them has a weight, a ramp or a schedule.
- **Guidance.** The stages of the task (reach, clamp, lift and carry to the branch, thread and let go, at rest on the
  tree, arm home) are a potential, and the reward is its discounted difference between consecutive steps. Standing
  still earns nothing, and what a stage pays is returned when the stage is lost.
- **Costs.** Fixed action-rate and joint-velocity costs, the joint-limit terms, and one charge for an episode that
  ends in a failure.
- **Check.** `scripts/probes/probe_hang_outcome.py` holds every term to states and violations of known size (trees
  moved at set rates, hanging mugs pressed with set forces, the recorded starts held still, random actions) and
  fails under each of its `--break` damages; with `--checkpoint` it reports what an existing policy would be paid;
  with `--learner` it builds the task's learner and steps it without an update.

Evaluate a checkpoint (the policy's mean action, no viewer, 256 worlds, from the pre-grasp and from home; the tree on
its real mass bracket, from its handover pose and from home). This is the gate, not the training curves:

```
TASK=tree CKPT=logs/rsl_rl/trossen_mug_lift/<run>/model_N.pt scripts/experiments/trossen_rig_standard_eval.sh
```

Where these two tasks differ from the five rules, each waiting for a ruling or for work:

- **Limiter.** They train at 1.0 rad/s and 4.0 rad/s² (rule 1: 0.5 and 1.0). Not run on the arm.
- **Actions.** Absolute joint targets; the episode's action anchor is an observation. No relative actions (Marco,
  2026-12-08).
- **Gripper.** Latched binary open/close (`S2R_GRIP_BINARY=1`); the rig runtime carries the same latch and the
  exporter holds it to the simulation step by step. Not run on the arm.
- **Layout.** The rack stands turned 90° at (-0.05, 0.155) on the table, and the mug stands on its mark with the handle
  turned half a turn from the lift task's. Neither has been confirmed on the rig.
- **Body values.** The mug's bracket runs from the mass in TRI's model of the Inomata mug (0.018 kg) to 4.5 times it,
  the mass listed for plastic mugs of that maker and size (Marco, 2026-12-12, until the rig's mug is weighed;
  `S2R_MUG_MASS_SCALE="lo,hi"` replaces the bracket of the factor, and `0.909,1.1` is the one every policy up to the
  2026-12-12 rig students was trained on). The board's follows from its size at
  HDPE density, and the rack's bracket is an estimate. The tree's bracket runs from below the mass in TRI's model of
  it (0.232 kg, the density of wood for its shape) to the heaviest wooden trees of its size (0.55 kg);
  `S2R_TREE_MASS_KG="lo,hi"` replaces it. The tree's policy was trained on 0.8-2 kg trees, before this bracket.
  None of the four has been weighed on the rig, and no friction has been measured. `scripts/probes/probe_free_bodies.py --task board` (or `tree`) prints what each world
  drew and checks that every body rests, falls when raised, and slides and stops when nudged.
- **Board placement.** Each episode places the rack, with the board in its slot, off its mark by up to
  `S2R_RACK_SHIFT_M` along each table axis and `S2R_RACK_YAW_SHIFT_RAD` about the vertical
  (`standard_rewards.reset_rigid_placement`). The recorded mid-task starts hold for the mark only, so the episodes
  that take one stay on it. `probe_board_policy_extract.py` prints the placement each world drew, the board's seat
  in the rack, and a checkpoint's success by distance from the mark; `--rack_shift_m 0 --rack_yaw_rad 0` evaluates
  on the mark.
- **Rack push.** `rack_push` charges the length of the path the rack is moved along, read from its poses at the
  control step (`standard_rewards.free_body_path`, `S2R_RACK_PUSH_COST_PER_M` per meter), and the topple limit is
  measured from where the episode placed the rack. `probe_free_bodies.py --task board` kicks the rack a measured
  distance and holds the charge to it; `probe_board_policy_extract.py` reports what a checkpoint is charged.
  The board's policy predates both: it was trained with the rack on its mark and no working rack charge.
- **Tree push.** `tree_push` charges the length of the path the tree is moved along, like the rack's
  (`standard_rewards.free_body_path`, `S2R_TREE_PUSH_COST_PER_M` per meter); `probe_free_bodies.py --task tree` holds
  it to a kicked slide. The tree's policy was trained with a charge on the tree's velocity at the end of the control
  step, which a short shove outruns.
- **Standing footprint.** A pair of convex shapes gets one contact manifold of at most four points, and the mug and
  the tree each touch the table with a single piece, so each stands on four points of its rim instead of the whole
  rim. A kicked mug then tips onto its edge where a rigid mug would slide, and the tree tips under a smaller push at
  the branch than its base would take. `probe_free_bodies.py --task tree --contacts_out X.npz` dumps the contact
  points. The assets as authored are the default. Variants with the base cut into eight wedges, one manifold each,
  are written beside them (`MUG_TREE_RIGID=1 MUG_TREE_BASE_SECTORS=8` with `convert_mug_tree.py`,
  `MUG_BASE_SECTORS=8` with `convert_mug.py`) and selected with `S2R_TREE_USD` and `S2R_MUG_USD`; no policy has
  been trained on them. `probe_free_bodies.py --task tree` passes every check with the variants and fails the mug's
  slide with the assets as authored. The rack stands on many pieces and is not affected.
- **From scratch.** The board's policy was trained from scratch. The tree's came through a chain of resumed runs;
  its final recipe has not been trained from scratch.

## 8. Rig students of the board and the tree

One setup for both tasks (`trossen_plant_cfg.apply_rig_student`, task ids `IsaacContrib-BoardPick-Trossen-Distill-v0`
and `IsaacContrib-MugHang-Trossen-Std-Distill-v0`): a student distilled from the task's teacher in the teacher's
world, with the arm's plant on brackets around the identified one.

| | Teacher | Student |
|---|---|---|
| Reads | joint positions and velocities, object pose, pad force, goal, last action, action anchor | joint positions (encoder noise), the goal at its nominal pose, last action, action anchor; five steps of history |
| Arm gains | the identified plant | stiffness and damping each scaled per episode |
| Firmware goal time | 3 periods | a bracket around 3 periods |
| Command delay | the plant's transport delay | drawn per episode from a bracket (`S2R_STUDENT_DELAY_S`); the carriages share the arm's |
| Limiter's reading of the joint's motion | velocity at the command | change of position between the last two commands (`S2R_STUDENT_ACC_FROM_MOTION`) |
| Placement of the bodies | the task's ranges | the task's ranges times `S2R_STUDENT_PLACEMENT_SCALE` |
| Gripper action | the latch's raw action | the latch state the teacher commanded, a margin beyond its threshold (`S2R_STUDENT_GRIPPER_TARGET_MARGIN`) |
| Who steps the episode | the teacher | the student, and in a share of the episodes the teacher (`S2R_STUDENT_TEACHER_DRIVEN`) |
| Learning rate | PPO's schedule | geometric decay to `S2R_STUDENT_FINAL_LR` over the run |
| Tree task: a dropped mug | the episode goes on | ends the episode (`mug_down`) |

The limiter's acceleration cap compares the command's move with the joint's motion over the last period. Read from
the velocity at the instant of the command, that motion also carries the joint's motion within the period, which
depends on when in the period the delayed target lands: a teacher evaluated at another delay than it trained on then
fails. The student's limiter reads the motion from positions, which the rig's loop computes from the same two
readings (`spec.json` `deploy.acc_from_motion`, `Arm.command` in the rig script).

The gripper is a latch: it closes on an action below one threshold, opens on an action above another, and keeps
its state in between. A teacher changes it by one step beyond a threshold and then rests in the dead band, and it
reads its own last actions, which is how it remembers what it commanded. Neither survives a plain distillation. The
mean a student regresses onto the teacher's raw gripper action stays inside the dead band, so the student's latch
changes only by the rollout's action noise and never without it. And once the student writes anything else on the
gripper, the teacher reads that as its own memory. `TeacherGripperMemory` (the tasks' `teacher_adapter`, attached
to the learner by `attach_teacher_adapter`) stands between the two: the teacher is handed its own last gripper
actions in place of the env's, and the student's gripper target is the latch state the teacher's actions have
commanded since the episode's start, written the margin beyond the threshold that sets it.

The student cannot see the bodies, so it fails where the teacher would not, and what the teacher does in those
states is a recovery that reads the bodies: targets that differ between states the student cannot tell apart.
Three parts of the distillation keep those out of the student (`attach_teacher_adapter`, one hook for both tasks):

- The teacher steps a share of the episodes itself (the student's targets under the student's action noise), so
  every stage of the task is in the data on states where the teacher's action is the one to copy, whatever the
  student does in its own episodes.
- The tree task ends an episode whose mug lies on the table out of the grasp, off its start and not hung. The
  board task already ends on a fallen board or a moved rack.
- Each iteration fits the student to that iteration's rollouts alone. The learning rate decays over the run so
  the last student is the fit to many iterations and not to the last one.

A distillation's own log does not score its student: the logged episodes are stepped in part by the teacher, and
by a student that is refit every iteration on the trajectories it is stepping. A student is scored by a frozen
checkpoint in `trossen_rig_standard_eval.sh` (`PROBE_ARGS="--train_cfg --stochastic --multi_episode_s 50"` steps a
checkpoint as its run stepped it and tallies every finished episode; `--label_error` adds the student's error
against the distillation's target on its own rollouts, by second of the episode).

The run's student is chosen among its saved checkpoints, not taken as the last one. The tasks need the arm within
millimetres and the gripper within a control step or two, and two checkpoints 50 iterations apart can differ by
half the worlds, whatever the behavior loss says. Each saved checkpoint is evaluated frozen from the task's start
(`STARTS=handover` for the tree, `pregrasp` for the board); the best ones are evaluated again on another seed
(`PROBE_ARGS="--seed N"`) and from home at several placement fractions; the one that holds is exported
(`trossen_rig_student_export.sh` with its `CKPT`).

Every evaluation states the bodies' placement errors as a fraction of the task's own ranges (`PLACEMENT_SCALE`,
`--placement_scale`); without it the student's task runs at the fraction it is distilled under.

Distill, evaluate and export both students, one run at a time (resumable: same command, same `O`):

```
BOARD_TEACHER=<run>/<ckpt> TREE_TEACHER=<run>/<ckpt> O=../runlogs/<folder> scripts/experiments/trossen_rig_student_chain.sh
```

The chain exports the run's last checkpoint; the choice among checkpoints above is made with its parts.
Its parts: `trossen_rig_student.sh` (distillation), `trossen_rig_standard_eval.sh` with `STUDENT=1` (from home with
the move that hands over to the policy; `PLACEMENT_SCALE=0` puts every body on its mark; `POLICY=teacher` runs a
teacher's checkpoint in the student's world), `trossen_rig_student_export.sh` (the bundle, held to the simulation
with its own runtime acting on joint positions only).

The export's step-by-step check runs `EXPORT_ENVS` worlds; the tree's scene does not build at the exporter's own
four. The bundle's runtime in the loop runs on the CPU beside the simulation: with `OMP_NUM_THREADS=1
MKL_NUM_THREADS=1` it does not take the cores the simulation's own threads need.

A clip of a frozen student, env 0 from the task's start with the policy's mean action (the clip lands in the run's
`videos/play`; `--solver` puts the play script on the solver the run trained on, `--train_env_cfg` keeps the
distillation task's own world):

```
S2R_DEV_VIDEO=1 S2R_DEV_VIDEO_NUM_ENVS=64 ./isaaclab.sh -p scripts/reinforcement_learning/play.py --rl_library rsl_rl --task <Distill task id> --num_envs 64 --checkpoint <run>/<ckpt> --train_env_cfg --video --video_length 480 --viz newton --solver icf physics=newton
```

Check of the gripper targets and the hook: `scripts/probes/probe_gripper_labels.py` (paired worlds, one stepped
with a stand-in teacher's raw gripper action and one with the adapter's target: the env's latch and the env's own
observation are the truth; with `--checkpoint`, the share of episodes the teacher steps, what steps the env in
each kind of episode, and the learning rate over the run; `--break_it` puts in faults). `TEACHER_LABELS=1 POLICY=teacher` on the evaluation
script steps the env with the adapter's targets while the teacher acts: a teacher must do there what it does on
its raw actions.

Checks of the command path: `scripts/probes/probe_command_delay.py` (the delay counted from the drive targets, the
limiter's bound from recorded positions; `--break_it` puts in faults the checks must catch) and
`scripts/deploy/check_rig_limiter.py` (the rig script's `Arm.command` replayed on a trace of the simulation's
limiter). `scripts/probes/probe_rig_layout.py` prints where the bodies stand in the arm's base frame.

On the rig (the loop settings come from the bundle's `spec.json`; the runtime makes the move from home itself):

```
cd ~/trossen && uv run python slide_student/deploy_slide_student.py --export ~/Documents/code/to_rig/<bundle>
```

Not run on the arm: the limiter at 1.0 rad/s and 4.0 rad/s², the limiter on position differences, the latched
gripper, the handover moves, the hold before the gripper opens at the end of a board trial.

Videos: a viewer makes the physics model load the visual-only shapes, and the friction randomization then lands on
the wrong shapes. `S2R_DEV_VIDEO=1` (set by the launcher) keeps the model free of visual shapes and draws the collision
shapes instead. Configs with cameras still load them.
