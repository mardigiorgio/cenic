# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the exported slide student on the Trossen Stationary AI rig (skeleton).

The policy side is finished and verified (``vision_student_runtime.py`` + the export
directory from ``export_vision_student.py``). The two hardware hooks below are the only
rig-specific code: ``Cameras`` (the RealSense D405 colour streams the spec lists, full
640x480 frames, one grab thread per camera keeping only the latest frame; the runtime
crops each to its table box and resizes) and ``Arm`` (the trossen_arm driver: read joint
positions/velocities in the spec's joint order, send position targets).

The loop runs at the spec's control rate (30 Hz) on a monotonic clock and never blocks
on a camera: it uses whatever frame is newest. ``--dry_run`` replaces both hooks with
synthetic inputs to check the loop timing and the runtime on the rig machine before any
motor is armed.

  python deploy_slide_student.py --export logs/deploy/slide_student --dry_run
  python deploy_slide_student.py --export logs/deploy/slide_student --seconds 6
"""

from __future__ import annotations

import argparse
import threading
import time

import numpy as np
from vision_student_runtime import RateLimit, VisionStudentRuntime

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--export", type=str, required=True, help="directory with policy.pt and spec.json")
parser.add_argument("--seconds", type=float, help="trial length, defaults to the profiled bundle's duration or 6 s")
parser.add_argument(
    "--profiled", action="store_true", help="accept final setpoints from a checked slow rig bundle"
)
parser.add_argument("--dry_run", action="store_true", help="synthetic cameras and arm: loop timing only")
parser.add_argument("--device", type=str, default="cpu")
parser.add_argument("--ip", type=str, default="192.168.1.2", help="follower arm controller IP")
parser.add_argument("--serials", type=str, default="", help="cam_high=SERIAL,cam_low=SERIAL,cam_wrist=SERIAL")
parser.add_argument(
    "--check", action="store_true", help="read-only: print joint readings vs spec defaults and camera rates"
)
parser.add_argument("--home", action="store_true", help="move slowly to the home pose and exit")
parser.add_argument("--no_home_after", action="store_true", help="do not return to the home pose after the episode")
parser.add_argument(
    "--driver_velocity",
    action="store_true",
    help="feed the driver's instantaneous joint velocity to the policy instead of the position difference over "
    "the control period (the rig trial of 2026-09-11 showed the instantaneous reading spiking to 5 rad/s as the "
    "firmware snaps to each setpoint, and the policy dithering on it)",
)
parser.add_argument(
    "--snap_setpoints",
    action="store_true",
    help="send setpoints with goal_time 0 (the firmware snaps to each one) instead of one control period",
)
parser.add_argument(
    "--goal_time_periods",
    type=float,
    default=None,
    help="goal_time sent with each setpoint, in control periods. 1 = the firmware plans to arrive exactly when "
    "the next setpoint lands and brakes to zero there (a 30 Hz stutter if it does); 2 or 3 = it is still moving "
    "when the next setpoint replaces the goal, so the motion stays continuous",
)
parser.add_argument(
    "--trajectory",
    type=str,
    default="",
    help="open-loop test: play this CSV of q_des_j0..j6 at the control rate instead of the policy "
    "(scripts/probes/probe_openloop_trajectory.py make), same rate limit, same logging",
)
parser.add_argument("--no_log", action="store_true", help="do not write trial_<time>_io.csv")
parser.add_argument(
    "--feedforward",
    action="store_true",
    help="send each setpoint with its own velocity (setpoint change over the period) as the driver's feedforward "
    "velocity, so the firmware's interpolation continues at that speed instead of restarting from rest every "
    "period (the 2026-09-13 logs show the wrists ringing at 5-8 Hz on the restarts)",
)
parser.add_argument("--cap_scale", type=float, default=1.0, help="scale every joint's velocity cap (1.0 = the spec's)")
parser.add_argument(
    "--lag_beta",
    type=float,
    default=1.0,
    help="first-order lag on the policy's targets before the rate limit, applied += beta * (target - applied). "
    "The policies were trained with this very lag drawn per episode (spec actuation_dr.first_order_lag_beta), so a "
    "beta inside that bracket is a trained condition; 0.8 damps a 30 Hz direction zigzag fivefold. 1.0 = off",
)
parser.add_argument(
    "--no_sag_comp",
    action="store_true",
    help="do not add the spec's sag_compensation_rad to the arm setpoints. The sim's PD sags under the arm's weight "
    "(joint sits about 0.04 rad off its setpoint on the shoulder joints) and the policy compensates for it; the rig's "
    "integrator does not sag, so the loop adds the sim's measured sag to what it sends and the real arm ends where "
    "the sim arm would (2026-09-13 open-loop test)",
)
parser.add_argument(
    "--snap", action="store_true", help="with --check: save each camera's frame and the student's view as PNGs"
)
args = parser.parse_args()


class Cameras:
    """The RealSense colour streams at 640x480; one grab thread per camera, newest frame
    wins, never blocks the control loop. Cropping and resizing happen in the runtime.

    UNTESTED ON THE RIG (written 2026-09-11 from the pyrealsense2 API without hardware):
    run ``--check`` first, it prints each camera's frame rate and shape.
    """

    def __init__(self, names: list[str], serials: dict[str, str]):
        import pyrealsense2 as rs  # imported lazily so --dry_run does not need it

        self.names = names
        self._latest: dict[str, np.ndarray] = {}
        self._count: dict[str, int] = {n: 0 for n in names}
        self._lock = threading.Lock()
        self._stop = False
        self._pipes = {}
        for name in names:
            cfg = rs.config()
            cfg.enable_device(serials[name])
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
            pipe = rs.pipeline()
            pipe.start(cfg)
            self._pipes[name] = pipe
        self._threads = [threading.Thread(target=self._grab, args=(n,), daemon=True) for n in names]
        for th in self._threads:
            th.start()

    def _grab(self, name: str) -> None:
        pipe = self._pipes[name]
        while not self._stop:
            frames = pipe.wait_for_frames()
            color = frames.get_color_frame()
            if not color:
                continue
            img = np.array(color.get_data(), copy=True)  # (480, 640, 3) RGB uint8, ours to keep
            with self._lock:
                self._latest[name] = img
                self._count[name] += 1

    def latest(self) -> dict[str, np.ndarray]:
        with self._lock:
            if len(self._latest) < len(self.names):
                raise RuntimeError(f"waiting for the first frame of {set(self.names) - set(self._latest)}")
            return dict(self._latest)

    def counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._count)

    def close(self) -> None:
        self._stop = True
        for pipe in self._pipes.values():
            pipe.stop()


# Sim carriage joints open to 0.044 m each; the driver reports ONE gripper value. Set
# this to (driver gripper reading when fully open) / 0.044 after jogging the gripper
# with --check. 1.0 assumes the driver's value is the per-finger displacement.
GRIPPER_DRIVER_PER_SIM = 1.0


class Arm:
    """The trossen_arm driver (WXAI follower over Ethernet), restricted to what the policy
    contract needs: read positions/velocities in the spec's joint order, send position
    targets. Joint order in the driver: joints 0..5 then the gripper (7 values).

    UNTESTED ON THE RIG (written 2026-09-11 from the trossen_arm demo API): run
    ``--check`` first, it only reads and prints; ``--home`` moves to the home pose slowly.
    """

    def __init__(self, joint_names: list[str], ip: str, clear_error: bool = True):
        import trossen_arm

        self.ta = trossen_arm
        self.joint_names = joint_names
        self.driver = trossen_arm.TrossenArmDriver()
        self.driver.configure(
            trossen_arm.Model.wxai_v0, trossen_arm.StandardEndEffector.wxai_v0_follower, ip, clear_error
        )
        self.n = self.driver.get_num_joints()
        if self.n != 7:
            raise RuntimeError(f"expected 7 driver joints (6 arm + gripper), got {self.n}")
        self._armed = False

    def arm_position_mode(self) -> None:
        self.driver.set_all_modes(self.ta.Mode.position)
        self._armed = True

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """Positions (rad, carriages in m) and velocities in the spec's 8-joint order."""
        q = np.asarray(self.driver.get_all_positions(), dtype=np.float32)
        qd = np.asarray(self.driver.get_all_velocities(), dtype=np.float32)
        g = q[6] / GRIPPER_DRIVER_PER_SIM
        gd = qd[6] / GRIPPER_DRIVER_PER_SIM
        return np.concatenate([q[:6], [g, g]]), np.concatenate([qd[:6], [gd, gd]])

    def command(self, arm_targets: np.ndarray, gripper_targets: np.ndarray, goal_time: float, ff_vel=None) -> None:
        """Position targets: six arm joints (rad) and the two carriages (m, averaged into
        the driver's single gripper value), non-blocking. With goal_time = one control
        period the firmware interpolates to each setpoint over the period and the joint
        moves at the setpoint's own rate, which the loop keeps under the sim's cap; with
        goal_time 0 it snaps to each setpoint as fast as it can. ``ff_vel`` (7 values)
        goes to the driver as the goal's feedforward velocity."""
        if not self._armed:
            raise RuntimeError("call arm_position_mode() first")
        g = float(np.mean(gripper_targets)) * GRIPPER_DRIVER_PER_SIM
        goal = [float(x) for x in arm_targets] + [g]
        if ff_vel is None:
            self.driver.set_all_positions(goal, goal_time, False)
        else:
            self.driver.set_all_positions(goal, goal_time, False, [float(v) for v in ff_vel])

    def home(self, seconds: float = 3.0) -> None:
        """Slow blocking move to the Trossen home pose (joints 1 and 2 at pi/2, gripper open)."""
        self.arm_position_mode()
        home = [0.0, np.pi / 2, np.pi / 2, 0.0, 0.0, 0.0, 0.044 * GRIPPER_DRIVER_PER_SIM]
        self.driver.set_all_positions(home, seconds, True)


class NoCameras:
    """A state-only policy (the reach test) needs no frames."""

    def latest(self):
        return {}

    def counts(self):
        return {}

    def close(self):
        pass


class SyntheticRig:
    """Stand-in for --dry_run: still frames, joints resting at the spec's defaults."""

    def __init__(self, spec: dict):
        self.profiled = "command_profile" in spec
        self.names = spec["obs_groups_2d"]
        self.hw = (480, 640)
        self.q = np.array(spec["joints"]["default_pos"], dtype=np.float32)
        self.rng = np.random.default_rng(0)

    def latest(self):
        return {n: self.rng.integers(0, 255, size=(*self.hw, 3), dtype=np.uint8) for n in self.names}

    def read(self):
        return self.q.copy(), np.zeros_like(self.q)

    def command(self, arm_targets, gripper_targets, goal_time=0.0, ff_vel=None):
        if self.profiled:
            self.q += (np.concatenate((arm_targets, gripper_targets)) - self.q) / 3.0
        else:
            self.q[: len(arm_targets)] = 0.9 * self.q[: len(arm_targets)] + 0.1 * arm_targets

    def close(self):
        pass


def main() -> int:
    rt = VisionStudentRuntime(args.export, device=args.device, profiled=args.profiled)
    spec = rt.spec
    period = 1.0 / float(spec["control_hz"])
    if args.profiled:
        # Reject incompatible paths before opening the hardware connection.
        if not (args.dry_run or args.check) and not spec.get("home_check", {}).get("success_at_end", 0):
            raise SystemExit("A profiled trial needs a successful from-home simulation with this bundle")
        if (args.trajectory or args.home or args.snap_setpoints or args.feedforward
                or args.cap_scale != 1.0 or args.lag_beta != 1.0 or args.goal_time_periods not in (None, 3)):
            raise SystemExit("Profiled trials require the bundle's setpoints and three firmware periods")
        arm_names = [f"follower_left_joint_{j}" for j in range(6)]
        grip = ["follower_left_left_carriage_joint", "follower_left_right_carriage_joint"]
        if (spec["joints"]["names"][:6] != arm_names or sorted(spec["joints"]["names"][6:]) != sorted(grip)
                or spec["actions"]["arm"]["joint_names"] != arm_names
                or sorted(spec["actions"]["gripper"]["joint_names"]) != sorted(grip)):
            raise SystemExit("The profiled bundle's joints do not match this driver")
        args.goal_time_periods = 3.0
        args.no_sag_comp = True
        # Hold the last target. Automatic homing would bypass the profile and could release a held object.
        args.no_home_after = True
        duration = float(spec["deploy"]["seconds"])
        args.seconds = duration if args.seconds is None else args.seconds
        if not np.isfinite(duration) or not period <= args.seconds <= duration:
            raise SystemExit("Invalid duration for profiled trial")
    else:
        args.seconds = 6.0 if args.seconds is None else args.seconds
        args.goal_time_periods = 10.0 if args.goal_time_periods is None else args.goal_time_periods
    caps = spec.get("velocity_cap_per_joint_rad_s") or [None] * len(spec["joints"]["names"])
    caps = [None if c is None else c * args.cap_scale for c in caps]
    limiter = None if args.profiled else RateLimit(caps, period)
    sag = np.zeros(6, dtype=np.float32)
    if not args.no_sag_comp and spec.get("sag_compensation_rad"):
        sag = np.array(spec["sag_compensation_rad"][:6], dtype=np.float32)
        print(f"[deploy] adding the sim's gravity sag to the arm setpoints: {np.round(sag, 4).tolist()} rad")
    if args.dry_run:
        cams = arm = SyntheticRig(spec)
    else:
        serials = dict(kv.split("=") for kv in args.serials.split(",") if kv)
        missing = [c for c in spec["obs_groups_2d"] if c not in serials] if spec["obs_groups_2d"] else []
        if missing:
            raise SystemExit(f"--serials must map every camera; missing {missing}")
        arm = Arm(spec["joints"]["names"], args.ip)
        if args.home:
            arm.home()
            print("[deploy] at home")
            return 0
        cams = Cameras(spec["obs_groups_2d"], serials) if spec["obs_groups_2d"] else NoCameras()
        if args.check:
            time.sleep(2.0)
            q, qd = arm.read()
            print("[check] joint      reading    spec default   cap rad/s   (rad, carriages m)")
            for n, a, d, c in zip(spec["joints"]["names"], q, spec["joints"]["default_pos"], caps):
                print(f"[check] {n:36s} {a:+8.4f} {d:+8.4f} {('-' if c is None else f'{c:6.2f}'):>10s}")
            for g, a in spec.get("actuators", {}).items():
                print(f"[check] sim gains {g}: kp {a['stiffness']} kd {a['damping']} effort {a['effort_limit']}")
            c0 = cams.counts()
            time.sleep(2.0)
            c1 = cams.counts()
            for n in spec["obs_groups_2d"]:
                print(f"[check] {n}: {(c1[n] - c0[n]) / 2.0:.1f} fps, frame {cams.latest()[n].shape}")
            if args.snap:
                from PIL import Image

                for n, img in cams.latest().items():
                    Image.fromarray(img).save(f"snap_{n}.png")
                    view = rt.student_view(img, n)
                    Image.fromarray(view).resize((view.shape[1] * 8, view.shape[0] * 8), Image.NEAREST).save(
                        f"snap_{n}_student.png"
                    )
                    print(f"[check] wrote snap_{n}.png (camera) and snap_{n}_student.png (what the student sees)")
            cams.close()
            return 0
        if args.profiled:
            q, qd = arm.read()
            offset = np.abs(q - np.asarray(spec["joints"]["default_pos"]))
            if (not np.isfinite(q).all() or not np.isfinite(qd).all()
                    or offset[:6].max() > 0.05 or offset[6:].max() > 0.004 or np.abs(qd[:6]).max() > 0.05):
                raise SystemExit("Expected a stationary arm at the bundle's open home pose")
        arm.arm_position_mode()
    rt.reset()
    steps = int(args.seconds / period)
    late = 0
    t0 = time.monotonic()
    goal_time = 0.0 if args.snap_setpoints else period * args.goal_time_periods
    sent_prev = None
    lagged = None
    if args.lag_beta < 1.0:
        print(f"[deploy] first-order lag on the targets, beta {args.lag_beta}")
    print(f"[deploy] setpoints sent with goal_time {goal_time * 1e3:.1f} ms")
    traj = None
    if args.trajectory:
        import csv

        with open(args.trajectory) as f:
            traj = [[float(r[f"q_des_j{i}"]) for i in range(7)] for r in csv.DictReader(f)]
        steps = len(traj)
    names = spec["joints"]["names"]
    log_rows = []
    q_prev = None
    last_send = None
    for k in range(steps):
        deadline = t0 + (k + 1) * period
        frames = cams.latest()
        q, qd_driver = arm.read()
        # The sim policy sees the joint velocity at 30 Hz, effectively the mean velocity
        # over a control step; the driver's instantaneous reading catches the firmware's
        # intra-step snap. The position difference over the period is the sim's quantity.
        qd = qd_driver if args.driver_velocity or q_prev is None else (q - q_prev) / period
        q_prev = q
        if traj is None:
            out = rt.step(frames, q, qd)
            raw, arm_t, grip_t = out["raw_action"], out["arm_targets"], out["gripper_targets"]
        else:
            raw = np.zeros(spec["action_dim"], dtype=np.float32)
            arm_t = np.array(traj[k][:6], dtype=np.float32)
            grip_t = np.array([traj[k][6], traj[k][6]], dtype=np.float32)
        wanted = np.concatenate([arm_t + sag, grip_t])
        if args.lag_beta < 1.0:
            lagged = wanted if lagged is None else lagged + args.lag_beta * (wanted - lagged)
            wanted = lagged
        target = wanted if args.profiled else limiter(wanted, q)
        ff = None
        if args.feedforward:
            prev_sent = target if sent_prev is None else sent_prev
            ff7 = np.concatenate(
                [(target[:6] - prev_sent[:6]) / period, [float(np.mean(target[6:8] - prev_sent[6:8])) / period]]
            )
            ff = ff7
        sent_prev = target.copy()
        if args.profiled:
            # Never burst out late ticks to catch up with an old deadline.
            if last_send is not None and time.monotonic() - last_send > 2.0 * period:
                raise RuntimeError("Missed a full control period. Aborting the trial.")
            last_send = time.monotonic()
            deadline = last_send + period
        arm.command(target[:6], target[6:8], goal_time, ff)
        if not args.no_log:
            q_next, qd_next = arm.read()
            row = {"step": k, "t_s": time.monotonic() - t0}
            row.update({f"obs_jpos_{n}": float(q[i] - spec["joints"]["default_pos"][i]) for i, n in enumerate(names)})
            row.update({f"obs_jvel_{n}": float(qd[i]) for i, n in enumerate(names)})
            row.update({f"OUT_raw_{i}": float(v) for i, v in enumerate(raw)})
            row.update({f"OUT_target_{n}": float(arm_t[i]) for i, n in enumerate(names[:6])})
            row.update({f"OUT_gripper_{n}": float(grip_t[i]) for i, n in enumerate(names[6:8])})
            row.update({f"SENT_setpoint_j{i}": float(target[i]) for i in range(6)})
            row["SENT_setpoint_j6"] = float(np.mean(target[6:8]))
            row.update({f"MEAS_next_q_{n}": float(q_next[i]) for i, n in enumerate(names)})
            row.update({f"MEAS_next_qd_{n}": float(qd_next[i]) for i, n in enumerate(names)})
            log_rows.append(row)
        now = time.monotonic()
        if now > deadline:
            late += 1
        else:
            # Acquire the next joint reading at the next tick, after the wait.
            time.sleep(deadline - now)
    wall = time.monotonic() - t0
    print(f"[deploy] {steps} steps in {wall:.2f} s ({steps / wall:.1f} Hz), {late} late steps")
    if log_rows:
        import csv

        name = time.strftime("trial_%Y-%m-%d_%H-%M-%S") + ("_traj" if traj is not None else "") + "_io.csv"
        with open(name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
            w.writeheader()
            w.writerows(log_rows)
        print(f"[deploy] wrote {name} ({len(log_rows)} rows): upload it to Drive rig/ for the analysis")
    # The policy's own state machine returns the arm to the home pose after delivery;
    # the loop still homes slowly afterwards so the rig always ends where it started.
    if not args.dry_run and not args.no_home_after:
        arm.home(seconds=3.0)
        print("[deploy] returned to home")
    cams.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
