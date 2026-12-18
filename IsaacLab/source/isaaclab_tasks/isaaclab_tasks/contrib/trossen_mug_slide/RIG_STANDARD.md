# Trossen rig standard

The slow rig profile covers slide, mug lift, mug tree and cutting board.
Run the commands below from `IsaacLab/`. The experiment launchers source
`scripts/experiments/trossen_rig_profile.sh`. Direct Python commands need the same environment.

## 1. What the speed limits mean

At 30 Hz the arm can request **0.01667 rad per joint per period**. The change in that
increment is limited to **0.001111 rad per period**. These correspond to 0.5 rad/s
and 1.0 rad/s². Each setpoint must be within the joint limits and at most 0.3 rad
from the latest measured joint position. These are the project's slow-lift settings.
They bound the six arm commands. The gripper, actual joint speeds, tool speed and
contact forces need separate checks. All four default slow training tasks also
penalize each joint's peak simulated speed above the command cap over the
available physics steps of each control period. The penalty is a learning
signal. Actual joints can still exceed the command speed.

The old acceleration rule used the measured motion of a lagging arm. A step in the
policy target could keep the command moving past the goal. The new command starts
at measured position from rest. Each increment is compared with the previous
**command** increment. The remaining distance to the nearer of the goal, joint
limit and lead clamp determines when to brake. A stationary joint can therefore
stop accumulating lead before it reaches the clamp. An infeasible command or
invalid reading terminates that simulation world and faults the runtime.

The simulator uses `FirmwareJointPositionAction` in `trossen_mug_slide/mdp.py`.
The exported runtime uses `scripts/deploy/rig_command_profile.py` for the same
trajectory. Both keep the command history across handover. The firmware still
plans over three control periods. The simulator models this response and applies
the transport delay to the position and velocity together. Adding another
low-pass filter or rate limiter changes what the policy controls.

Train a new teacher for each task. A run saves its resolved command settings in
`rig_motion.json` next to the checkpoints. Resume, distillation, evaluation and
export compare those settings. Preserve the file when copying checkpoints.
`S2R_RIG_PROFILE=legacy` is for reproducing historical board and tree runs that
predate these settings. A slow checkpoint cannot be exported through that path.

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

The state students use a five-step history. Slide, board and tree students also read the
arm action anchor. The deployed policy has no measured velocity input. The lift
uses the continuous gripper from the plant task. Its two carriage targets
are individually clipped to 0–44 mm and averaged into the single driver command
before firmware interpolation. Slide holds the gripper open.
Board and tree use the existing latched gripper.

## 3. Training and checking one task

Run the CPU tests, then the Isaac Lab smoke checks. The latter exercise outward and
return moves and two training iterations per task. They do not command a robot.

```bash
python scripts/deploy/test_rig_command_profile.py
python scripts/deploy/test_rig_runtime.py
python scripts/probes/test_rig_delivery.py
python scripts/probes/test_hang_discovery.py
scripts/experiments/trossen_rig_smoke.sh
```

Set `TASK` to `slide`, `lift`, `tree` or `board`. The first training command runs
in the foreground. Choose the teacher and student checkpoints by their results from
home. The run variables below are directory names under `logs/rsl_rl/trossen_mug_lift/`.
The checkpoint variables are file names such as `model_900.pt`.

```bash
export TASK=tree
DETACH=0 scripts/experiments/trossen_rig_standard.sh
CKPT="logs/rsl_rl/trossen_mug_lift/$TEACHER_RUN/$TEACHER_CKPT" STARTS=home scripts/experiments/trossen_rig_standard_eval.sh
TEACHER_RUN="$TEACHER_RUN" TEACHER_CKPT="$TEACHER_CKPT" DETACH=0 scripts/experiments/trossen_rig_student.sh
STUDENT=1 STARTS=home CKPT="logs/rsl_rl/trossen_mug_lift/$STUDENT_RUN/$STUDENT_CKPT" scripts/experiments/trossen_rig_standard_eval.sh
STUDENT_RUN="$STUDENT_RUN" CKPT="$STUDENT_CKPT" NAME="${TASK}_slow" scripts/experiments/trossen_rig_student_export.sh
```

Read `success_at_end` in the evaluation JSON. It requires the entire last second
of the first episode. The probes stop one tick before automatic timeout. A reset,
drop or transient pass cannot qualify. `motion` reports command speed, acceleration,
lead, runtime disagreement and sampled simulated joint velocities separately.

| Task | Policy time | Extra handover from home | Final condition |
|---|---:|---:|---|
| Slide | 12 s | 0 s | Mug upright, quiet and within 5 cm of goal, arm quiet at home |
| Lift | 10 s | 0 s | Mug raised over 4 cm, clamped and within 5 cm of goal |
| Mug tree PPO | 25 s | 0 s | Mug hanging at rest, hand released and arm at home |
| Cutting board | 18 s | 0 s for `policy_home`, 5 s for `home` | Both pads gripping the board fully, pinch point within 5 cm |

The exporter compares raw actions, arm goals, gripper latch and the final arm
commands against the simulator. It then runs the exported code in a separate
from-home simulation. The launcher leaves the new files in a staging directory
on failure, including if no world finishes successfully. A nonzero count alone
does not establish repeatability or hardware readiness. Review the full count,
failure modes and measured speed traces before considering hardware.
The default export folder is `~/Documents/code/to_rig`.

```bash
python scripts/deploy/deploy_slide_student.py --dry_run --profiled --no_log --export "$HOME/Documents/code/to_rig/${TASK}_slow"
```

The dry run uses synthetic joint readings. The repository driver is distinct from
the separate checkout at `~/trossen/slide_student`. A profiled driver must load
the new runtime with `profiled=True` and use `arm_targets` exactly once as the
six final setpoints. `arm_goal` is for diagnostics. The versioned action map lives
under `command_profile.actions`. Legacy runtimes cannot load that map.
The repository driver checks joint order and the starting pose. It rejects
overrides that would change the profile, stops issuing new commands after a missed
full period and leaves the last target in place at the end. Its gripper unit
conversion, joint order, timing, stop behavior and actual joint motion need
independent verification on the rig. These software checks are not a safety system.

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

## 6. What changed in slow training

- The slide return reward now requires the mug to remain settled at the goal.
- The lift teacher and student start every training episode at home.
- The board uses 30% practice starts. The slow mug-tree teacher learns from home
  with the mug on the table in every world.
- The board curriculum advances on a sustained full-pad hold at the goal.
- The tree curriculum uses a 0.55 to 1.0 kg starting bracket and progresses to the
  configured target bracket. Insertion guidance projects the branch radius through
  the handle opening. The previous 10 mm lateral plateau could give full alignment
  credit to a branch that would hit the rim. A released mug must actually hang to earn
  the hang reward. Return shaping and the curriculum use the current stable hang.
  `task_done` also requires the arm to remain home.
- These settings are training hypotheses. The historical results in sections 4 and 5
  predate this profile.

### Reading mug lift results

`TASK=lift` trains the plant task with a continuous gripper. PPO supplies all
arm and gripper actions from home. The slow lift disables `grow_approach`
and the pregrasp and clamp resets. The pregrasp pose remains available for
diagnostic replay.

Approaching the mug earns progress until the first grip. Pulling away empty
gives back that progress. The reward uses the distance from the pad midpoint
to the mug's bounding cylinder. Reaching has no preferred side or jaw
opening. Both pad centres must sit at least 4 mm below the rim and
experience opposing forces. The centre of pressure on each finger must
be within 13.1 mm of its pad centre, the half-diagonal of the face.
Two pads inside the mouth incur a penalty.

The first verified grip earns 10 points. The first verified side-to-side
grasp in an episode costs 10 points, cancelling that bonus if it comes first.
The pads must be on opposite sides of the mug with at least 60 mm between
them in the plane of the rim. An open gripper incurs no cost during the
approach. A single-wall pinch earns the ordinary grip reward. Set
`S2R_LIFT_WIDE_GRASP_COST=0` to compare against a home-only run with no
wide-grip penalty.

New lifting progress earns partial credit below 4 cm while the grip is valid.
The delivery reward starts after 30 consecutive qualifying steps and stops if
the grip or goal is lost. A successful delivery counts regardless of grip
style. The position target has no tilt requirement.

The standard launcher sets the ceiling on PPO's action standard deviation to
0.5 through iteration 350, then lowers it to 0.14 by 700 and 0.04 by 900.
Override `RSL_STD_CEILING_SCHEDULE` for shorter training runs. Use a fresh
teacher for this change. To evaluate older teacher checkpoints with independent
carriage commands and their original observations, set `S2R_LIFT_SHARED_GRIPPER=0`.
The physical grip check still applies. For the original
slow lift before pad-based scoring, set `S2R_LIFT_RIM_GRASP=0`.

- `Metrics/success_rate` uses the final second of home episodes.
- `lift_near_rim`, `lift_seated`, `lift_grasped` and `lift_raised` report stages
  reached at least once. `lift_outside_grasp` tracks episodes with a verified
  wide grasp and `lift_wall_grasp` tracks single-wall pinches.
- Use `success_at_end` for evaluation. Compare `ever_clamped` with
  `ever_lifted` to see whether the grasp held during liftoff.
  `ever_both_inside` detects entry into the cup and `both_grasp_types`
  counts trials where both common grip styles were detected.
  `withdrew_before_grasp` counts trials where the pad midpoint came within
  8 cm above the rim and rose at least 3 cm before the first clamp.
  Check `held_tilt_median_deg` as well. The teacher sees simulated object pose and
  contact. Test the deployable student independently from home.

Compare both starting poses using the PPO mean action first. Use the noisy
replay to diagnose reliance on exploration. The last command shifts the mug
by up to 5 mm along each horizontal axis.

```bash
TASK=lift STARTS="home pregrasp" CKPT="$CKPT" scripts/experiments/trossen_rig_standard_eval.sh
TASK=lift STARTS=home CKPT="$CKPT" PROBE_ARGS=--stochastic TAG_SUFFIX=_noisy \
  scripts/experiments/trossen_rig_standard_eval.sh
TASK=lift STARTS=home CKPT="$CKPT" PROBE_ARGS="--mug_xy_m 0.005" TAG_SUFFIX=_5mm \
  scripts/experiments/trossen_rig_standard_eval.sh
```

### Reading board and slide results

PPO supplies every action in these training runs. The board's saved practice
states initialize a single simulation frame. Levels 0 and 1 already put the
pinch point inside the 5 cm goal, so slow training excludes them. Set
`S2R_BOARD_HELD_FRACTION=0` to disable all saved board starts.

`Metrics/success_rate` uses the latest finished episode per world, excluding
saved starts. `Metrics/completed_worlds` gives the denominator. A zero rate with
zero completed worlds means there are no results for that group yet. Both tasks
require the final 30 control steps to pass together. An early failure clears
success. The probes report the corresponding count as `success_at_end`.

| Metric under `Metrics/` | What it counts |
|---|---|
| `home_success_rate`, `bank_success_rate`, `practice_success_rate` | Board results from home, the approach curriculum, and saved states, respectively |
| `board_clamped`, `board_extracted`, `board_reached_goal` | A clamp, a clamped lift clear of the slot, or a clamped visit to the goal at any time |
| `board_full_pad_grasp`, `board_full_pad_at_end` | Both pad footprints engaged at some point or on the last step |
| `slide_ever_placed`, `slide_placed` | A second of settled placement at some point or at the end, independent of arm position |

The board reward pays for improving pad coverage before closure. Extraction and
carry progress scale with depth. Only a continuous full-pad hold at the goal
earns ongoing reward. Each pad's projected footprint must clear all board edges
by at least 5 mm. The allowed variation across each face is under 2 mm and the
centre must be within 1 mm of the corresponding board face. The grasp needs
opposing contact and 5 to 400 N per pad in simulation. These are training
thresholds. The mesh and net contact forces cannot show how pressure is
distributed. `success_rate_physical` now has the same requirements as success.

The slide reward pays for new progress toward the goal and a one-time settled
placement. Losing placement reopens the push phase. The mug must stay upright,
on the table, within 5 cm and slower than 0.05 m/s while the arm stays quiet at
home for the last second. Both tasks penalize simulated arm joint speeds above
the configured command cap. This penalty does not enforce a measured speed limit.

Run the following with `CKPT` set to a board checkpoint. The slow PPO evaluation
defaults to these two starts. `policy_home` uses the policy from the first step.
Explicit `STARTS=home` still includes the separate five-second rig approach.
Use `PROBE_ARGS=--stochastic` only to diagnose dependence on exploration noise.

```bash
TASK=board STARTS="pregrasp policy_home" CKPT="$CKPT" scripts/experiments/trossen_rig_standard_eval.sh
```

### Reading mug-tree results

The slow `TASK=tree` teacher (`S2R_HANG_DISCOVERY=1`) controls all 25 seconds
from the first action. The arm resets at home with its action offset at home.
There is no recorded start, handover motion or object-following reset. Start
a fresh run because earlier checkpoints have different observation dimensions.
The teacher now observes where the live tip and axis are relative to the handle,
including signed offsets at the plane of the opening. These follow the current
poses of both objects. With command braking active the teacher also observes
each joint's command lead and rate. No command from a prior episode is visible
on reset. The rig observation groups omit the clean handle features.

PPO starts with an action standard deviation ceiling of 0.30 through iteration
250. The launcher lowers the ceiling linearly to 0.14 at iteration 500 and
0.08 at 900. `RSL_STD_CEILING_SCHEDULE` overrides these values. The policy
still chooses every arm and gripper action.
The existing rig student and the alternative `tree-outcome` task still use
their own handover and reset conventions.

| Progress | Maximum points per episode | What earns credit |
|---|---:|---|
| Approach | 12 + 12 | Move toward the rim, then straddle the wall with the pad faces in the mug frame |
| Pickup | 10 + 4 | Apply an opposing clamp and lift through the first 4 cm |
| Carry | 8 + 72 | Retain clearance, bring the handle to the exposed tip and align the opening with the projected branch cylinder |
| Retained insertion | 30 + 20 | Advance the handle over the tip through 6 mm and increase insertion depth up to 2 cm |
| Best attempt | 30 + 36 + 24 | Improve alignment, reach 12 mm of clean insertion and open the hand while threaded |
| Opening at depth | 48 | Request opening while seated, then clear both pads |
| Settling | 20 + 20 | Extend the longest continuous released hang and the longest simultaneous hang at home, each up to 30 steps |

Approach and pickup pay only for new bests. Carry pays the signed change in
credit, scaled continuously by clamped clearance up to 4 cm. Clearance uses the
lowest point of the tilted cup cylinder. Moving away gives back approach points.
The handle also costs 6 points per metre of travel beyond the decrease in
distance to the live tip. A closed loop costs its full length. The score is
frozen for up to three steps of missing contact after a lift. Losing support
costs the remaining carry credit, including at timeout.

Entry requires a clamped lift within the last three steps and crossing both
the live tip and its previous location. The near-tip score measures the
projected error across the opening at two scales. A centered approach 2 cm
outside the tip scores more than pressing the narrow edge of the opening
against it. Support transfers to the branch over the first 6 mm, avoiding
a large jump in credit for a grazing touch. Withdrawal loses the retained
entry and depth credit and requires a fresh insertion.

The best-attempt reward pays only for improvement over the best alignment,
depth and release reached in this episode. The release score scales with
current insertion depth, up to 12 mm. An opening request inside the latch
deadband can earn at most 6 points. Opening the latch brings the total to
12, and both pads clearing the mug brings it to 24. Repeated attempts at the
same depth and opening earn no additional best-attempt points.

A separate 48-point allowance gives feedback on each opening request while
the peg is at least 12 mm through the handle and the tree is within limits.
At 30 Hz, each qualifying step spends 1/18 of the remaining allowance.
A closed latch can earn at most 65% of the amount spent. An open latch earns
80% while a pad still touches the mug. Clearing both pads while open earns
the entire remainder. Withdrawing and reinserting cannot refill the allowance.
The gripper still uses the rig's opening and closing thresholds.

The tree motion cost still saturates at 20 points. In slow from-home PPO and evaluation, tilt past
0.17 rad or slide over 5 cm no longer ends an episode. While outside either
limit, the mug cannot gain carry or insertion credit and the hang and home
hold counters reset. After recovery, a retained insertion can earn credit
and the policy can start a fresh hold. Robot, command and physics faults
still end the episode.

The ongoing hang and home rewards start after 30 continuous steps of a
supported, released, calm hang on an upright tree. They stop if the hang
breaks. Slow PPO allocates 60% of the home reward rate to the arm pose
requested before braking and 40% to the measured pose. The request is
computed from the action scale and offset. Its score is
`1 / (1 + (distance_rad / 0.55)^2)`. This gives immediate feedback when
different requests would cause the same rate-limited motion. The measured
pose uses a broad 2 rad scale (15%) and a 0.2 rad scale (25%). Separately,
`home_progress` pays 50 points per radian of new best measured improvement
from the first stable hang, with a 4 rad cap. Re-entering the stable hang
cannot earn the same progress again.

Only the measured pose determines completion. The norm of the six arm
joint errors must stay below 0.2 rad throughout the last second while
the mug stays hung. `Metrics/home_at_last_step` tests only the final
sample. `Metrics/home_at_last_step_distance` reports the mean final
error in radians among stable hangs. Use `Metrics/hung_and_home` and
the evaluation's `success_at_end` for the full hold.

The training log reports `Metrics/thread_attempt`,
`Metrics/thread_then_topple`, `Metrics/hang_success` and
`Metrics/hung_and_home`. The historical `thread_then_topple` metric records
a limit violation during or after an entry, even if the tree recovers.
For slow from-home runs, `tilt_limit_after_entry` counts a lean above the
configured angle and `slide_limit_after_entry` counts a shift beyond the
distance limit. A single attempt can count toward both. None of these
measures establishes that the tree fell over.
`Metrics/tree_limit_exceeded` counts episodes crossing either limit and
`Metrics/tree_recovered` counts those back inside both limits at the end.
Both rates use all completed episodes in the start group as the denominator.
`Metrics/closest_tip_m` averages each lifted episode's closest clamped
approach before entry. `Metrics/deep_entry` and `Metrics/released_on_branch`
report how often an episode reached 12 mm of insertion and how often the hand
opened with both pads clear at that depth. Check `hang_success` separately
for the final stable, supported hang.

W&B videos show the mean action in world zero by default. The other worlds
sample the policy. Check `Metrics/lift_rate` alongside `Metrics/drop_after_lift`,
`Metrics/retreat_10cm_after_lift` and `Metrics/handle_travel_m`. The last three
measure loss of support, retreat from the closest approach and mean handle
path length among episodes with a full lift. Use the fixed checkpoint evaluation
below to measure the mean policy across all worlds.

Run the following from `IsaacLab` in the repository environment. The smoke
check runs two PPO updates. The next command starts training from scratch.
Use the actual checkpoint path for `CKPT` when evaluating.

```bash
python scripts/probes/test_hang_discovery.py
SMOKE=1 TASK=tree scripts/experiments/trossen_rig_standard.sh
TASK=tree DETACH=0 scripts/experiments/trossen_rig_standard.sh
TASK=tree CKPT="$CKPT" SEED=43 TAG_SUFFIX=-s43 scripts/experiments/trossen_rig_standard_eval.sh
```

For the state-policy baseline, compare deterministic evaluations on multiple
held-out seeds with the final tree mass range. Read `levels.policy_home` in
each JSON report. Compare `ever_clamped`, `ever_lifted`, `thread_attempt`,
`thread_then_topple`, `stable_hang_at_end` and `success_at_end` against
`worlds`. Only the last success count requires both the hang and the return
home. Review motion and early terminations before moving on to perception.
The reward weights and success rate still need validation in simulation.

## 7. Board and tree with every body free (2026-12-10)

The cutting board, the dish rack, the mug and the tree are free rigid bodies. Both tasks train as teachers on
fixed-step ICF (1/450 s) from one launcher and are judged by one evaluation script; their rig students are section 8.

| | Board out of the rack | Mug onto the tree |
|---|---|---|
| Task id | `IsaacContrib-BoardPick-Trossen-v0` | `IsaacContrib-MugHang-Trossen-Std-v0` (`-Outcome-v0`: the same task on the outcome reward, below) |
| Config | `trossen_plate_rack/trossen_plate_rack_env_cfg.py` | `trossen_mug_tree/trossen_sim2real_cfg.py` (`TrossenMugHangStdEnvCfg`) |
| Rewards | `trossen_mug_lift/standard_rewards.py` | the same, and `trossen_mug_tree/standard_hang.py` |
| Recorded starts | `trossen_plate_rack/data/board_held_starts.json` | `trossen_mug_tree/data/hang_held_starts.json` |
| Episode starts | the pre-grasp, walked back to home as the policy succeeds (`grow_approach`) | slow PPO starts at home with the mug on the table. Recorded starts are available to the older configurations and diagnostic probes |
| After success | holds the board at the goal | lets go and returns the arm to home |

Train, from scratch (detached; the log goes to `../runlogs/rig_standard`; refuses to start beside another run):

```
TASK=board scripts/experiments/trossen_rig_standard.sh
```

```
TASK=tree scripts/experiments/trossen_rig_standard.sh
```

The tree on the outcome reward (`trossen_mug_tree/hang_outcome.py`, `trossen_hang_outcome_cfg.py`) keeps the
original recorded starts. It uses its own rewards and learner noise with the same scene, actions and terminations. One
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
- **Outcome curves.** `Curriculum/task_success` counts episodes from the table that hang the mug. `Curriculum/task_done` counts episodes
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

The slow tree evaluation runs the checkpoint's mean action from home for 256 worlds with the final tree mass range.

```
TASK=tree CKPT=logs/rsl_rl/trossen_mug_lift/<run>/model_N.pt scripts/experiments/trossen_rig_standard_eval.sh
```

Where these two tasks differ from the five rules, each waiting for a ruling or for work:

- **Limiter.** The slow launchers use section 1. Historical board and tree runs used 1.0 rad/s and 4.0 rad/s².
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
| Acceleration reference | Previous command increment | Previous command increment |
| Placement of the bodies | the task's ranges | the task's ranges times `S2R_STUDENT_PLACEMENT_SCALE` |
| Gripper action | the latch's raw action | the latch state the teacher commanded, a margin beyond its threshold (`S2R_STUDENT_GRIPPER_TARGET_MARGIN`) |
| Who steps the episode | the teacher | the student, and in a share of the episodes the teacher (`S2R_STUDENT_TEACHER_DRIVEN`) |
| Learning rate | PPO's schedule | geometric decay to `S2R_STUDENT_FINAL_LR` over the run |
| Tree task: a dropped mug | the episode goes on | ends the episode (`mug_down`) |

The slow profile uses position feedback for the lead clamp and command history for
acceleration. The legacy setting `S2R_STUDENT_ACC_FROM_MOTION` has no effect on
braked commands.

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

The old `probe_command_delay.py` and `check_rig_limiter.py` replay the legacy motion
rule. For slow commands use `probe_limiter_speed.py --moves 2 --check` in the
profile environment and section 3's export replay. The layout probe
`scripts/probes/probe_rig_layout.py` reports the body positions in the arm frame.

Videos: a viewer makes the physics model load the visual-only shapes, and the friction randomization then lands on
the wrong shapes. `S2R_DEV_VIDEO=1` (set by the launcher) keeps the model free of visual shapes and draws the collision
shapes instead. Configs with cameras still load them.
