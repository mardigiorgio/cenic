# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# ruff: noqa: E501

"""Write IMPLEMENTATION.md for the rig: everything an implementation of the deploy loop needs,
generated from the exported spec.json files so every number is the number the policies were
exported with.

  python scripts/deploy/write_implementation_doc.py --reach to_rig/reach_test --slide to_rig/slide_student_slow --out to_rig/IMPLEMENTATION.md
"""

from __future__ import annotations

import argparse
import json
import os

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reach", type=str, required=True)
parser.add_argument("--slide", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument(
    "--battery",
    type=str,
    default="",
    help="battery.json of the slide student's probe_s2r_battery run; its cells go into section 14",
)
parser.add_argument(
    "--slide_env_yaml",
    type=str,
    default="",
    help="params/env.yaml of the slide student's training run: the delay, lag and gain ranges it trained with (the spec's actuation_dr records the export-time configuration)",
)
args = parser.parse_args()


def load(d):
    with open(os.path.join(d, "spec.json")) as f:
        return json.load(f)


R, S = load(args.reach), load(args.slide)
J = S["joints"]["names"]
caps = S["velocity_cap_per_joint_rad_s"]
period = 1.0 / S["control_hz"]


def r(x, n=4):
    return round(float(x), n)


def trained_dr(env_yaml: str) -> dict | None:
    """Delay, lag and gain ranges from a training run's params/env.yaml."""
    if not env_yaml:
        return None
    import yaml

    with open(env_yaml) as f:
        cfg = yaml.load(f, Loader=yaml.UnsafeLoader)
    arm = cfg["actions"]["arm_action"]
    gains = cfg["events"].get("arm_gains") or {}
    params = gains.get("params", {}) if isinstance(gains, dict) else {}
    return {
        "delay": (int(arm["min_delay"]), int(arm["max_delay"])),
        "lag": tuple(float(v) for v in arm["lag_beta_range"]),
        "kp": tuple(float(v) for v in params.get("stiffness_distribution_params", (1.0, 1.0))),
        "kd": tuple(float(v) for v in params.get("damping_distribution_params", (1.0, 1.0))),
    }


DR = trained_dr(args.slide_env_yaml)


def lag_text() -> str:
    return f"beta {DR['lag'][0]:g} to {DR['lag'][1]:g}" if DR else "beta 0.5 to 1.0"


def battery_section():
    """Section 14: the slide student's battery cells (probe_s2r_battery.py) from --battery, a battery
    directory (every <cell>.json in it) or one battery.json. Placement cells become 3x3 grids."""
    if not args.battery:
        return ""
    cells = {}
    if os.path.isdir(args.battery):
        for name in sorted(os.listdir(args.battery)):
            if name.endswith(".json") and name != "battery.json":
                with open(os.path.join(args.battery, name)) as f:
                    c = json.load(f)
                if "p" in c:
                    cells[c["cell"]] = c
        head = os.path.join(args.battery, "battery.json")
        meta = {}
        if os.path.exists(head):
            with open(head) as f:
                meta = json.load(f)
    else:
        with open(args.battery) as f:
            meta = json.load(f)
        cells = {n: c for n, c in meta["cells"].items() if "p" in c}
    order = {"base": 0, "ood": 1, "diag": 2, "solver": 3}
    rows = [
        [
            n,
            c["group"],
            c["description"],
            f"{c['successes']}/{c['episodes']} = {c['p']:.2f}",
            f"[{c['lo']:.2f}, {c['hi']:.2f}]",
        ]
        for n, c in sorted(cells.items(), key=lambda kv: (order.get(kv[1]["group"], 9), kv[0]))
        if c["group"] != "placement"
    ]
    episodes = cells["nominal"]["episodes"] if "nominal" in cells else next((c["episodes"] for c in cells.values()), 0)
    out = (
        "\n"
        + f"Slide battery ({meta.get('load_run', '')[:19]} / {meta.get('checkpoint', '')}, {episodes} episodes per cell, Wilson 95 % intervals):\n"
    )
    out += table(rows, ["cell", "group", "world", "success", "interval"]) + "\n"
    out += (
        "The rig's loop (goal_time 10 periods, servo holding the setpoint with no gravity sag) is the"
        " `servo_stiff_lag10` cell; `servo_stiff_lag5` is the five-period loop, `servo_stiff` one period,"
        f" `servo_lag5` the lag on the sim's sagging actuator. The trained lag bracket ({lag_text()} per step)"
        " does not contain the deployed lags (0.2 and 0.17), so these are the sim's out-of-distribution check of"
        " what the rig runs.\n"
    )
    for prefix, label in (("rig10_mug", "ten-period loop"), ("rig_mug", "five-period loop")):
        grid = [
            [f"{a:+d} cm ahead"]
            + [
                f"{cells[f'{prefix}_a{a:+d}_l{left:+d}']['p']:.2f}" if f"{prefix}_a{a:+d}_l{left:+d}" in cells else ""
                for left in (-4, 0, 4)
            ]
            for a in (-4, 0, 4)
        ]
        if any(v for row in grid for v in row[1:]):
            out += f"\nPlacement map, {label}: success with the mug pinned at an offset from its mark (rows: ahead of the mark, columns: to the arm's left; negative = short or right):\n"
            out += table(grid, ["mug offset", "-4 cm left", "on the line", "+4 cm left"]) + "\n"
    return out


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n\n" + "\n".join(out) + "\n"


doc = []
doc.append(f"""# Trossen rig implementation contract

Generated {__import__("datetime").date.today()} from the exported policies:
reach `{R["load_run"]} {R["checkpoint"]}`, slide `{S["load_run"]} {S["checkpoint"]}`.
Everything below is what the policies were trained and exported with. The reference
implementation is `deploy_slide_student.py` + `vision_student_runtime.py` in every bundle; if
you write your own loop, match every item here.

## 1. Files in a bundle

- `policy.pt`: TorchScript. Slide: `model(obs_1d, [img_cam_high, img_cam_low])`, reach: `model(obs_1d)`. Returns the raw action, shape (1, 8).
- `spec.json`: every number in this document, machine-readable.
- `vision_student_runtime.py`: builds the observation exactly as the sim did, runs the model, maps to joint targets, rate-limits (class `RateLimit`), crops and normalizes camera frames (`table_view_tensor`).
- `deploy_slide_student.py`: the 30 Hz loop, driver and camera hooks, logging, `--check`, `--home`, `--trajectory`.

## 2. Control loop

- Rate: {S["control_hz"]:.0f} Hz, period {period * 1e3:.2f} ms, scheduled on a monotonic clock (deadline = t0 + (k+1) x period; sleep to the deadline, never accumulate drift).
- Per step, in this order: read joint positions and velocities -> build the observation -> policy -> raw action -> joint targets (scale, offset, clip) -> rate limit -> send setpoint -> log.
- Every step is logged to `trial_<time>_io.csv` (columns in section 12). Upload it after each run.

## 3. Joints, units, home

Joint order everywhere (observations, actions, spec): `{", ".join(J)}`. Radians for the six arm joints; metres for the two gripper carriages (each finger's travel, 0 closed to 0.044 open).

Home pose (the sim's default, the reset pose, the start of every episode):
{table([[j, r(v)] for j, v in zip(J, S["joints"]["default_pos"])], ["joint", "home (rad or m)"])}

Driver mapping: the trossen_arm driver reports 7 values (joints 0 to 5, then ONE gripper value). The two carriage joints both take the driver's gripper value divided by `GRIPPER_DRIVER_PER_SIM`, and the commanded gripper is the mean of the two carriage targets times it. Verify with `--check`: the open gripper must read about 0.044; otherwise set `GRIPPER_DRIVER_PER_SIM = reading / 0.044`.

## 4. Observation contract

### 4.1 Reach ({R["load_run"][:19]})
- Terms in order: {", ".join(f"{t['name']} ({t['dim']})" for t in R["student_terms"])}; history {R["history_length"]} (no history, one frame). Total {sum(t["dim"] for t in R["student_terms"])} values.
- `joint_pos`: measured position minus the home pose (table above), per joint.
- `joint_vel`: joint velocity, rad/s (m/s for the carriages). Use the position difference over one period, `(q - q_prev) / {period:.4f}`; the driver's instantaneous reading carries the intra-period ring the sim never shows. First step: the driver's reading.
- `target_object_position`: the constant `{[r(v, 3) for v in R["command"]]}` (rig frame, section 10).
- `actions`: the previous step's raw action, clipped to +-{R["raw_action_clip"]:.0f}; zeros on the first step.
- No cameras.

### 4.2 Slide ({S["load_run"][:19]})
- Terms in order: {", ".join(f"{t['name']} ({t['dim']})" for t in S["student_terms"])}; each term keeps a history of {S["history_length"]} control steps flattened OLDEST FIRST (the first step fills every slot with the current value). Total {S["history_length"] * sum(t["dim"] for t in S["student_terms"])} values.
- `joint_pos`, `joint_vel`, `actions` as for the reach.
- `target_object_position`: the constant goal pose `{[r(v, 3) for v in S["command"]]}` = (x, y, z, qx, qy, qz, qw) in the rig frame: the mug's goal, section 10.
- Cameras: `{", ".join(S["obs_groups_2d"])}` (section 9), each a (3, {S["image"]["height"]}, {S["image"]["width"]}) tensor, passed as a list in that order.

## 5. Action contract

- The policy outputs 8 raw values; clip each to +-{S["raw_action_clip"]:.0f} for the last-action observation (the model's output is used unclipped for the targets, the joint clips below bound them).
- Joint target = raw x scale + offset, then clipped to the joint's range:
{table([[j, r(sc, 3), r(off), f"[{r(c[0], 3)}, {r(c[1], 3)}]"] for j, sc, off, c in zip(J, S["actions"]["arm"]["scale"] + S["actions"]["gripper"]["scale"], S["actions"]["arm"]["offset"] + S["actions"]["gripper"]["offset"], S["actions"]["arm"]["clip"] + S["actions"]["gripper"]["clip"])], ["joint", "scale", "offset (= home)", "clip"])}
- The offsets are the home pose: a zero action holds home.

## 6. Setpoint protocol (this is what fixed the ring)

1. Rate limit per joint, on the commanded setpoint: `setpoint += clip(target - setpoint, -cap x period, +cap x period)`, with the caps below; start the setpoint at the measured position; never let the setpoint lead the measured position by more than 0.3 rad (a blocked joint must not wind up).
{table([[j, c] for j, c in zip(J, caps)], ["joint", "cap (rad/s or m/s)"])}
2. Send with `driver.set_all_positions(goal7, goal_time={10 * period:.4f}, blocking=False)`: goal_time = TEN PERIODS (`--goal_time_periods 10`, the deploy script's default), the loop that delivered the mug on 2026-09-13. The firmware restarts a quintic move from the measured position toward the newest goal every period; with the plan restarted every 33 ms that acts as a first-order lag of 0.17 per step (fitted on the rig; time constant 200 ms) on top of the rate limit. The servo trails the setpoint by 0.07 to 0.12 rad rms, the wrists' 99th-percentile speed is 1.0 to 1.1 rad/s and the finger root bottoms out 0.2 cm above the base plane (Trossen URDF forward kinematics of the trial logs). That trailing is what the policy learned against: the sim's PD sags under the arm's weight and the lag randomization ({lag_text()}) kept the arm behind its setpoints, so the policy commands more than it expects to get.
   - Do not go beyond 10 periods without watching the finger contact: the tabletop is about 1 cm below the base plane and at 10 periods the fingertips are at the surface. More lag makes the policy command deeper (finger root 3.3 cm above the base plane at one period, 0.4 to 0.5 cm at five, 0.2 cm at ten).
   - One period (33 ms, the first protocol): the servo tracked the setpoints within 0.02 rad, the wrists twitched at 2 to 6 rad/s and the mug was pushed past the goal. The policy runs at the caps on 71 to 100 % of its steps and reverses direction 1 to 5 times per second; with no lag every reversal is an impulse into the table. Five periods delivered too, but only after moving the mug about on its mark; ten delivered on its first run.
   - goal_time 0 snaps and rang the joints at 2 to 5 rad/s (2026-09-11). `--cap_scale 0.5` is a no-go: at half the caps the policy cuts the reach short (finger root 11 cm above the base plane) and never touches the mug.
3. Do not add filters on top of that (no extra lag, no smoothing). The policy was trained against a setpoint that moves at most cap x period per control step; the goal_time lag is the only softening. The battery cell `servo_stiff_lag10` (section 14) is the sim's model of this loop and the `rig10_mug_*` cells map where the mug must sit for it.

## 7. Actuator reference (the sim's model of the rig)

The sim drives each joint with an implicit PD on the rate-limited setpoint (the cap is a per-physics-tick clamp on the target's rate, not a physics velocity limit). Vendor gains, effort limits and caps per group:
{table([[g, a["stiffness"], a["damping"], a["effort_limit"], a["velocity_cap_rad_s"], ", ".join(a["joints"])] for g, a in S["actuators"].items()], ["group", "kp", "kd", "effort limit", "cap", "joints"])}
On the rig the firmware runs its own position loop with its own gains; do not try to set these. The randomization brackets in section 8 are what the policies tolerate. The open-loop trajectory test (`openloop_test.tar.gz`) measures whether the rig's response matches this model.

## 8. Randomization the policies were trained under (tolerances)

{table([["reach", R["actuation_dr"]["action_delay_control_steps"], R["actuation_dr"]["first_order_lag_beta"], R["actuation_dr"]["kp_scale"], R["actuation_dr"]["kd_scale"]], ["slide", list(DR["delay"]), list(DR["lag"]), list(DR["kp"]), list(DR["kd"])] if DR else ["slide", S["actuation_dr"]["action_delay_control_steps"], S["actuation_dr"]["first_order_lag_beta"], S["actuation_dr"]["kp_scale"], S["actuation_dr"]["kd_scale"]]], ["policy", "action delay (control steps)", "first-order lag beta", "kp scale", "kd scale"])}
{"The slide row comes from the student's training run parameters (params/env.yaml); the spec's actuation_dr block records the export-time configuration." if DR else ""}
Measured on the rig (2026-09-11 trial): the joints follow a setpoint within one control step (33 ms), tracking error under 0.011 rad while moving; the sim's step response matches the rig with about 30 % more overshoot on the rig.
Slide also: table friction 0.20 to 0.50, mug friction 0.15 to 0.30, mug mass and centre of mass randomized, mug spawn +-5 cm and +-10 deg around the mark.

## 9. Cameras (slide only)

- Cameras: `cam_high` (top-down mast camera) and `cam_low` (low mast camera), the vendor's calibrated D405 prims. The wrist camera is NOT used.
- Stream: 640 x 480 RGB at 30 fps. One grab thread per camera, keep only the newest frame, never block the control loop on a camera.
- Serial mapping: `--serials cam_high=SERIAL,cam_low=SERIAL`.
- Preprocessing per frame, in this order (`table_view_tensor`):
  1. crop the normalized box (x0, y0, x1, y1) as fractions of the frame: pixel bounds = round(fraction x size);
{table([[c, b] for c, b in S["image"]["crop"].items()], ["camera", "crop box (x0, y0, x1, y1)"])}
  2. area-resize the crop to {S["image"]["width"]} x {S["image"]["height"]} (aspect ratio is NOT preserved);
  3. scale to [0, 1] (divide by 255); subtract the per-channel mean over the crop;
  4. CHW layout, float32.
- The sim rendered these cameras at {S["image"]["render"][0]} x {S["image"]["render"][1]} and applied the same fractions; the rig applies them to 640 x 480. The boxes cover the slide lane in cam_high (far rail to the table's near edge) and the mug's slab in cam_low (from just above the mug's height down to the frame's bottom edge).
- Before a slide run: `--check --snap` writes `snap_<cam>.png` (the camera) and `snap_<cam>_student.png` (after the crop); compare with the sim renders `cam_high_crop_v6.png`, `cam_low_crop_v4.png`, `cam_high_student_v6_128x96.png`, `cam_low_student_v4_128x96.png` in Drive rig/. The rails and the table edges should land at the same places in the crop.
- What the student saw in training: lighting, table, mug, arm and curtain colours re-drawn every step, camera pose jitter +-5 mm / +-2 deg, per-frame gain, contrast, brightness, 2-pixel shifts and noise.

## 10. Frames, placement, targets

- Rig frame: origin at the tabletop centre, x across the table width (positive AWAY from the camera masts), y along the length (positive toward the left arm's base plate, which sits at (-0.02, +0.4575, +0.039)), z up; tabletop surface at z = 0.02.
- Mug placement (slide): bottom-centre on the table's lengthwise midpoint mark (45.75 cm forward of the left arm's base-plate centre, under the top camera), handle toward the left arm's base plate. Sim: (-0.020, 0.000, 0.021). The policy was trained with the mug anywhere within +-5 cm of that mark.
- Slide goal: `{[r(v, 3) for v in S["command"][:3]]}` = 30.5 cm from the mark across the table width, away from the camera masts, at the same distance from the base plate. Success in sim: mug upright within 5 cm of the goal, at rest, held 1 s.
- Reach target: `{[r(v, 3) for v in R["command"]]}` = 15 cm above the tabletop centre (13 cm over the surface), measured to the fingertip midpoint.

## 11. Timing and the state machine

- Reach: 6 s episodes in training; run `--seconds 6`. Expect the fingertips at the point within about 3 s and holding.
- Slide: 8 s episodes in training; run `--seconds 16` and let the peel-away stop end the run (the 2026-09-13 deliveries peeled at 3.5 to 3.7 s). The policy's own state machine pushes the mug to the goal, holds it, then returns the arm toward the home pose by itself; the loop homes slowly afterwards anyway (`--no_home_after` disables that).
- Episodes start from the home pose; `--home` first.

## 12. Logging and analysis

Every run writes `trial_<time>_io.csv`: `step, t_s, obs_jpos_*, obs_jvel_*, obs_target_*, obs_lastact_*, OUT_raw_*, OUT_target_*, OUT_gripper_*, SENT_setpoint_j0..j6, MEAS_next_q_*, MEAS_next_qd_*`. Upload to Drive rig/. On the training machine:
- `scripts/probes/probe_rig_trial_report.py --csv <trial> --export <bundle> --fig report.png`: timing, ring per joint, tracking lag, setpoint rate against the caps, policy dither, and a replay of the policy with the velocity input zeroed.
- `scripts/probes/probe_openloop_trajectory.py sim/compare`: plays the sent setpoints through the sim and overlays the rig's response (the plant test).
- `scripts/probes/probe_playback_rig_log.py`: replays the measured joint positions in sim through the top-down camera.

## 13. Safety

E-stop in reach. The caps bound every joint's commanded speed (0.5 rad/s on the shoulder joints, 0.75 on the wrists); the joint clips keep every target inside the rig's ranges by 0.05 rad; the lead clamp stops wind-up on a blocked joint. If a fault trips, send the driver's error text and the trial CSV.

## 14. Sim reference results

- Reach export contract check: max |runtime - sim| action error {R["contract_check"]["max_abs_action_error"]:.1e} over {R["contract_check"]["steps"]} steps.
- Slide export contract check: {S["contract_check"]["max_abs_action_error"]:.1e} over {S["contract_check"]["steps"]} steps.
- Every slide bundle's README states its battery verdict; a bundle is a rig candidate only with GO or CAUTION and a collapsing blind cell.
{battery_section()}""")
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w") as f:
    f.write("\n".join(doc))
print(f"[doc] -> {args.out}")
