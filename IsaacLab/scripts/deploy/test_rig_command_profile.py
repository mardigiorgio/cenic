# SPDX-License-Identifier: BSD-3-Clause
"""Run offline with python scripts/deploy/test_rig_command_profile.py. Requires only NumPy."""

import unittest

import numpy as np

if __package__:
    from .rig_command_profile import CommandProfileFault, RigCommandProfile
else:
    from rig_command_profile import CommandProfileFault, RigCommandProfile


DT = 1.0 / 30.0
SPEED = 0.5
ACCEL = 1.0
LEAD = 0.3
ONES = np.ones(6, dtype=np.float32)


def make_profile():
    return RigCommandProfile(DT, SPEED, ACCEL, LEAD, -3 * ONES, 3 * ONES)


class ProfileTest(unittest.TestCase):
    def trace(self, goals, initial=0.0, stalled=False):
        profile = make_profile()
        q = ONES * initial
        commands = [q.copy()]
        for goal in goals:
            cmd = profile.step(goal, q)
            self.assertEqual(cmd.dtype, np.float32)
            self.assertTrue(np.all(np.abs(cmd - q) <= LEAD + 2e-7))
            self.assertTrue(np.all(np.abs(cmd) <= 3.0))
            commands.append(cmd)
            if not stalled:
                # Illustrative firmware response only. No actuator or contact dynamics.
                q = q + (cmd - q) / 3.0
        commands = np.asarray(commands, dtype=np.float64)
        moves = np.diff(commands, axis=0)
        changes = np.diff(moves, axis=0, prepend=np.zeros((1, 6)))
        self.assertLessEqual(np.max(np.abs(moves)), SPEED * DT)
        self.assertLessEqual(np.max(np.abs(changes)), ACCEL * DT**2)
        return commands[1:]

    def test_discrete_arrival_and_hard_stops(self):
        goal = np.array([1.0, -2.6, 0.013, -0.0002, 4.0, -4.0], dtype=np.float32)
        target = np.clip(goal, -3, 3)
        cmd = self.trace([goal] * 240)
        self.assertTrue(np.all((cmd - target) * np.sign(target) <= 2e-6))
        np.testing.assert_allclose(cmd[-1], target, atol=1e-6)
        # The profile can attain the configured speed on sufficiently long moves.
        self.assertGreater(np.max(np.abs(np.diff(cmd[:, 1]))) / DT, 0.49)

    def test_one_radian_step_with_lag(self):
        cmd = self.trace([ONES] * 300)
        self.assertLessEqual(cmd.max(), 1.0 + 1e-6)
        np.testing.assert_allclose(cmd[76:], 1.0, atol=1e-6)

    def test_reversal_and_chattering_goals(self):
        goals = [ONES] * 35 + [-ONES] * 70 + [ONES, -ONES] * 40 + [ONES] * 220
        cmd = self.trace(goals)
        self.assertGreater(cmd[35, 0], cmd[34, 0])
        np.testing.assert_allclose(cmd[-1], ONES, atol=1e-6)

    def test_stall_brakes_before_lead_clamp(self):
        cmd = self.trace([ONES] * 150, stalled=True)
        np.testing.assert_allclose(cmd[-1], LEAD, atol=1e-6)

    def test_reset_inward_from_near_hard_stop(self):
        # A tighter software target clip must not cause a jump at startup.
        start = 2.99 * ONES
        p = make_profile()
        p.step(ONES, ONES)
        p.reset(start)
        got = p.step(2.90 * ONES, start)
        self.assertTrue(np.all((start - got > 0) & (start - got <= ACCEL * DT**2)))
        p.reset(3.0001 * ONES)
        self.assertTrue(np.all(p.step(2.9 * ONES, 3.0001 * ONES) <= 3.0))

    def test_infeasible_encoder_jump_latches_until_reset(self):
        p = make_profile()
        p.step(ONES, 0 * ONES)
        with self.assertRaises(CommandProfileFault):
            p.step(ONES, -ONES)
        with self.assertRaises(CommandProfileFault):
            p.step(ONES, 0 * ONES)
        p.reset(0 * ONES)
        np.testing.assert_array_equal(p.step(ONES, 0 * ONES), make_profile().step(ONES, 0 * ONES))

    def test_bad_inputs_never_issue_a_command(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaises(CommandProfileFault):
                make_profile().step(ONES * value, ONES)
            with self.assertRaises(CommandProfileFault):
                make_profile().step(ONES, ONES * value)
        with self.assertRaises(CommandProfileFault):
            make_profile().step([1, 2], ONES)
        with self.assertRaises(CommandProfileFault):
            make_profile().step(ONES, ONES * 4.0)
        for cap in (np.nan, np.inf, 0.0, -1.0):
            with self.assertRaises(ValueError):
                RigCommandProfile(DT, cap, ACCEL, LEAD, -ONES, ONES)
        with self.assertRaises(ValueError):
            RigCommandProfile(DT, SPEED, ACCEL, LEAD, ONES, -ONES)


if __name__ == "__main__":
    unittest.main()
