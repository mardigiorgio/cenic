# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The rig loop's command limiter against the simulation's, on a trace the simulation recorded.

``probe_command_delay.py --trace`` writes, for one world of a rig-student task, what the simulation's limiter read
and returned at every control step of one episode: the joints' positions and velocities, the policy's target, and
the shaped command. This script replays those readings and targets through the rig script's ``Arm.command`` (no arm:
the driver is a stand-in that takes the setpoints) and holds the setpoints it sends to the simulation's commands.

The replay runs twice: with the reading of the joint's motion the trace was made on, which must reproduce the
trace, and with the other reading, which must not; the second run shows the comparison tells the two apart.

No simulator and no arm are needed:

  python scripts/deploy/check_rig_limiter.py --trace ../runlogs/rig_standard/eval/limiter_trace_board.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--trace", type=str, required=True, nargs="+")
parser.add_argument(
    "--rig_script", type=str, default=os.path.expanduser("~/trossen/slide_student/deploy_slide_student.py")
)
parser.add_argument("--tol", type=float, default=2e-5, help="rad: the replay matches the trace within this")
parser.add_argument("--apart", type=float, default=1e-3, help="rad: the other reading misses the trace by more")
args = parser.parse_args()


def load_rig_script(path: str):
    """The rig script as a module; it parses its own command line at import, so it is given an empty one."""
    argv = sys.argv
    sys.argv = [path]
    try:
        spec = importlib.util.spec_from_file_location("rig_deploy", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


class Driver:
    """Takes the setpoints the loop sends."""

    def __init__(self):
        self.sent = []

    def set_all_positions(self, q, goal_time, blocking, *feedforward):
        self.sent.append(np.asarray(q, dtype=np.float64))


def replay(mod, trace: dict, from_motion: bool) -> np.ndarray:
    """The arm setpoints ``Arm.command`` sends for the trace's readings and targets."""
    arm = mod.Arm.__new__(mod.Arm)
    period = float(trace["period_s"])
    arm._armed = True
    arm.gripper_hold = None
    arm.sag = np.zeros(6)
    arm.lo, arm.hi = np.full(7, -np.inf), np.full(7, np.inf)
    arm.smooth_tau, arm._filt = 0.0, None
    arm.dt = period
    arm.vel_cap = np.array([float(trace["vel_cap_rad_s"])] * 6 + [10.0])
    arm.acc_cap = float(trace["acc_cap_rad_s2"])
    arm.acc_from_motion = from_motion
    arm._applied, arm._q7_cmd_prev, arm._sent_prev = None, None, None
    arm._streamer, arm.feedforward, arm.goal_time = None, False, 3.0 * period
    arm.driver = Driver()
    for q, qd, goal in zip(trace["q"], trace["qd"], trace["goal"]):
        arm._q7 = np.array(list(q) + [0.0])
        arm._qd7 = np.array(list(qd) + [0.0])
        arm.command(np.asarray(goal, dtype=np.float64), np.zeros(2))
    return np.stack(arm.driver.sent)[:, :6]


def main() -> int:
    mod = load_rig_script(args.rig_script)
    if abs(mod.LEAD_CLAMP_RAD - 0.3) > 1e-12:
        raise SystemExit(f"the rig script's lead clamp is {mod.LEAD_CLAMP_RAD}, the traces are made with 0.3")
    ok = True
    for path in args.trace:
        with open(path) as f:
            trace = json.load(f)
        if abs(float(trace["lead_rad"]) - mod.LEAD_CLAMP_RAD) > 1e-9:
            raise SystemExit(f"{path}: made with a lead clamp of {trace['lead_rad']}")
        cmd = np.asarray(trace["cmd"], dtype=np.float64)
        own = bool(trace["acc_from_motion"])
        moved = float(np.abs(np.diff(cmd, axis=0)).max())
        err_own = float(np.abs(replay(mod, trace, own) - cmd).max())
        err_other = float(np.abs(replay(mod, trace, not own) - cmd).max())
        name = {True: "positions", False: "velocity"}
        checks = [
            (
                "the trace moves",
                len(cmd) >= 60 and moved > 10 * args.apart,
                f"{len(cmd)} steps, largest move {moved:.4f} rad",
            ),
            (
                f"the rig loop reproduces the simulation's commands (motion from {name[own]})",
                err_own <= args.tol,
                f"largest difference {err_own:.2e} rad",
            ),
            (
                f"on the other reading (motion from {name[not own]}) it does not",
                err_other > args.apart,
                f"largest difference {err_other:.2e} rad",
            ),
        ]
        print(f"[rig-limiter] {path}")
        for label, passed, detail in checks:
            ok &= bool(passed)
            print(f"[rig-limiter] {'PASS' if passed else 'FAIL'}  {label}  ({detail})")
    print(f"[rig-limiter] {'ALL PASS' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
