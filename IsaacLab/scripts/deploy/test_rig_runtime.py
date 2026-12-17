# SPDX-License-Identifier: BSD-3-Clause
"""Exercise slow bundle loading, handover and faults on CPU. No Isaac Lab or arm driver."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .vision_student_runtime import VisionStudentRuntime
else:
    from vision_student_runtime import VisionStudentRuntime


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        names = [f"joint_{i}" for i in range(8)]
        self.pose = np.array([0.0] * 6 + [0.044] * 2, dtype=np.float32)
        self.vel = np.zeros(8, dtype=np.float32)
        self.spec = {
            "control_hz": 30.0,
            "command_profile": {
                "version": "discrete_brake_v1",
                "period_s": 1 / 30,
                "vel_cap_rad_s": 0.5,
                "acc_cap_rad_s2": 1.0,
                "lead_rad": 0.3,
                "lower": [-3.0] * 6,
                "upper": [3.0] * 6,
                "actions": {
                    "arm": {"joint_names": names[:6], "slice": [0, 6], "scale": [1.0] * 6,
                            "offset": [0.5] * 6, "clip": [[-2.0, 2.0]] * 6},
                    "gripper": {"joint_names": names[6:], "slice": [6, 8], "scale": [1.0] * 2,
                                "offset": [0.044] * 2, "clip": [[0.0, 0.044]] * 2,
                                "binary": {"open": 0.044, "close": 0.0, "latch_open": 0.65, "latch_close": 0.45}},
                },
            },
            "contract_check": {"pass": True},
            "deploy": {"goal_time_periods": 3, "command_source": "runtime"},
            "joints": {"names": names, "default_pos": self.pose.tolist(), "default_vel": self.vel.tolist()},
            "command": [0.0] * 7,
            "history_length": 5,
            "student_terms": [{"name": "joint_pos", "dim": 8}],
            "action_dim": 8,
            "raw_action_clip": 6.0,
            "obs_groups_2d": [],
            "image": {"height": 0, "width": 0},
            "handover": {"seconds": 0.2, "gripper_raw": 2.0, "fresh": True},
        }
        # Six ticks of positive motion, then an abrupt reversal and a gripper close.
        model = torch.nn.Linear(40, 8)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(-1.0)
        torch.jit.script(model).save(str(self.directory / "policy.pt"))

    def runtime(self, profiled=True):
        (self.directory / "spec.json").write_text(json.dumps(self.spec))
        return VisionStudentRuntime(str(self.directory), profiled=profiled)

    def test_profile_survives_fresh_handover(self):
        runtime = self.runtime()
        q = self.pose.copy()
        commands = [q[:6].copy()]
        for tick in range(100):
            out = runtime.step({}, q, self.vel)
            self.assertEqual(out["phase"], "handover" if tick < 6 else "policy")
            self.assertEqual(out["gripper_closed"], tick >= 6)
            np.testing.assert_allclose(out["arm_goal"], 0.5 if tick < 6 else -0.5)
            commands.append(out["arm_targets"])
            q[:6] += (commands[-1] - q[:6]) / 3.0
        moves = np.diff(np.asarray(commands, dtype=np.float64), axis=0)
        self.assertGreater(moves[6, 0], 0.0)
        self.assertLessEqual(np.abs(moves).max() * 30, 0.5)
        self.assertLessEqual(np.abs(np.diff(moves, axis=0)).max() * 900, 1.0)
        np.testing.assert_allclose(commands[-1], -0.5, atol=1e-6)

    def test_reset_only_after_fault(self):
        runtime = self.runtime()
        first = runtime.step({}, self.pose, self.vel)["arm_targets"]
        with self.assertRaises(ValueError):
            runtime.step({}, np.full(8, np.nan), self.vel)
        with self.assertRaises(RuntimeError):
            runtime.step({}, self.pose, self.vel)
        runtime.reset()
        np.testing.assert_array_equal(runtime.step({}, self.pose, self.vel)["arm_targets"], first)

    def test_continuous_gripper_matches_driver_average_after_clipping(self):
        del self.spec["handover"]
        profile = self.spec["command_profile"]
        grip = profile["actions"]["gripper"]
        del grip["binary"]
        grip["scale"] = [0.01, 0.08]
        # The raw actions are both -1. The negative second target clips to 0.
        independent = self.runtime().step({}, self.pose, self.vel)
        np.testing.assert_allclose(independent["gripper_targets"], [0.034, 0.0], atol=1e-7)
        profile["shared_gripper"] = True
        shared = self.runtime().step({}, self.pose, self.vel)
        np.testing.assert_allclose(shared["gripper_targets"], [0.017, 0.017], atol=1e-7)
        np.testing.assert_array_equal(shared["raw_action"], independent["raw_action"])

    def test_reject_wrong_caller_and_failed_export(self):
        with self.assertRaises(ValueError):
            self.runtime(profiled=False)
        self.spec["contract_check"]["pass"] = False
        with self.assertRaises(ValueError):
            self.runtime()
        self.spec["contract_check"]["pass"] = True
        self.spec["command_profile"]["vel_cap_rad_s"] = 1.0
        with self.assertRaises(ValueError):
            self.runtime()


if __name__ == "__main__":
    unittest.main()
