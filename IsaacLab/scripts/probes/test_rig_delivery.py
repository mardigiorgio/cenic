# SPDX-License-Identifier: BSD-3-Clause
"""CPU regression checks for the slow lift, board and slide metrics and rewards."""

import unittest
from types import SimpleNamespace as State
from unittest.mock import patch

import torch

from isaaclab.utils.math import quat_apply

from isaaclab_tasks.contrib.trossen_mug_lift import mdp as lift
from isaaclab_tasks.contrib.trossen_mug_lift import rig_pick
from isaaclab_tasks.contrib.trossen_mug_lift import standard_rewards as rewards
from isaaclab_tasks.contrib.trossen_mug_slide import mdp as slide
from isaaclab_tasks.contrib.trossen_plate_rack import mdp as board
from isaaclab_tasks.contrib.trossen_plate_rack.trossen_plate_rack_env_cfg import BOARD_SIZE


class Scene(dict):
    pass


class DeliveryTest(unittest.TestCase):
    def setUp(self):
        n = 4
        self.env = env = State(
            num_envs=n,
            device="cpu",
            step_dt=1 / 30,
            reset_terminated=torch.zeros(n, dtype=torch.bool),
            reset_buf=torch.ones(n, dtype=torch.bool),
            extras={},
        )
        goal = torch.tensor([[0.0, 0.0, 0.021, 0.0, 0.0, 0.0, 1.0]]).repeat(n, 1)
        self.xyz = goal[:, :3].clone()
        self.vel = torch.zeros_like(self.xyz)
        self.q = torch.zeros(n, 6)
        self.dq = torch.zeros_like(self.q)
        env.scene = Scene(
            robot=State(
                data=State(
                    root_pos_w=State(torch=torch.zeros_like(self.xyz)),
                    root_quat_w=State(torch=goal[:, 3:]),
                    joint_pos=State(torch=self.q),
                    default_joint_pos=State(torch=torch.zeros_like(self.q)),
                    joint_vel=State(torch=self.dq),
                )
            ),
            object=State(
                data=State(
                    root_pos_w=State(torch=self.xyz),
                    root_quat_w=State(torch=goal[:, 3:].clone()),
                    root_lin_vel_w=State(torch=self.vel),
                )
            ),
        )
        env.scene.env_origins = torch.zeros_like(self.xyz)
        self.cmd = cmd = object.__new__(lift.RigDeliveryCommand)
        cmd._env = env
        cmd._sample = cmd._finished = None
        cmd._names = ()
        env.command_manager = State(get_command=lambda name: goal, get_term=lambda name: cmd)

    def finish(self, ids=None):
        with patch.object(lift.ObjectPoseSuccessCommand, "reset", return_value={}):
            self.cmd.reset(ids)
        return self.env.extras["log"]

    def test_mug_grip_requires_valid_geometry_even_with_pad_forces(self):
        # Measured examples include a wall pinch and an outside grip about 76 mm wide.
        # Both pads in the bore and two pads on the same exterior wall must fail.
        pads = torch.tensor(
            [
                [[0.031, 0, 0.068], [0.039, 0, 0.068]],
                [[-0.038, 0, 0.069], [0.038, 0, 0.069]],
                [[-0.027, 0, 0.066], [0.030, 0, 0.066]],
                [[0.038, -0.01, 0.064], [0.038, 0.01, 0.064]],
            ]
        )
        env = self.env
        env.scene["object"].data.default_root_state = State(torch=torch.zeros_like(self.xyz))
        self.xyz[:, 2] = 0.05
        self.cmd.cfg = State(hold_force_range=(0.01, 400))
        active = torch.ones(4, dtype=torch.bool)
        with (
            patch.object(rig_pick, "pad_positions", return_value=pads),
            patch.object(lift, "clamp_grasp", return_value=active),
            patch.object(lift, "opposed_grasp", return_value=active.clone()),
        ):
            state = rig_pick.grip_state(env)
            self.assertEqual(state.straddling.tolist(), [True, False, False, False])
            self.assertEqual(state.outside.tolist(), [False, True, False, False])
            self.assertEqual(state.both_inside.tolist(), [False, False, True, False])
            self.assertEqual(state.lifted.tolist(), [True, True, False, False])
            active[0] = False  # Contacts with the wrong force directions.
            pads[1, :, 2] = 0.101  # Above the rim.
            self.assertFalse(rig_pick.grip_state(env).clamped.any())

    def test_mug_partial_lift_requires_grip_and_pays_each_height_once(self):
        self.cmd._compute_error = lambda: (torch.full((4,), 0.22), torch.zeros(4))
        self.cmd._compute_success = lambda d, tilt: d < 0.05
        term = rig_pick.mug_pickup(State(), self.env)
        valid = torch.tensor([True, False, True, True])
        rise = torch.zeros(4)
        state = rig_pick.GripState(torch.zeros(4), torch.ones(4), valid, torch.zeros_like(valid), ~valid, valid, rise)
        with patch.object(rig_pick, "grip_state", return_value=state):
            term(self.env)
            rise[:] = 0.01
            reward = term(self.env)
            self.assertGreater(reward[0], 0)
            self.assertLess(reward[1], 0)
            self.assertFalse(state.lifted.any())
            rise[:] = 0.0
            term(self.env)
            rise[:] = 0.01
            self.assertEqual(term(self.env)[0], 0)

    def test_mug_final_hold_excludes_practice_and_cannot_pay_for_inside_contacts(self):
        env = self.env
        env._held_started = torch.tensor([False, False, False, True])
        self.cmd._compute_error = lambda: (torch.zeros(4), torch.zeros(4))
        self.cmd._compute_success = lambda d, tilt: d < 0.05
        term = rig_pick.mug_pickup(State(), env)
        valid = torch.tensor([True, True, False, True])
        state = rig_pick.GripState(
            torch.zeros(4), torch.ones(4), valid, torch.zeros_like(valid), ~valid, valid, torch.ones(4)
        )
        with patch.object(rig_pick, "grip_state", return_value=state):
            for _ in range(29):
                reward = term(env)
                self.assertEqual(reward[0], 0)
                self.assertLess(reward[2], 0)
            self.assertFalse(term._stable.any())
            self.assertEqual(term(env)[0], 24)
            valid[1] = False
            term(env)
            logs = self.finish()
            self.assertAlmostEqual(logs["Metrics/success_rate"], 1 / 3)
            self.assertAlmostEqual(logs["Metrics/lift_both_inside"], 1 / 3)
            self.assertEqual(logs["Metrics/practice_success_rate"], 1.0)
            term.reset(torch.tensor([0, 2]))
            self.assertEqual(term._stable.tolist(), [False, False, False, True])
            self.assertFalse(term._ever[2].any())

    def test_full_pad_grip_rejects_tip_same_side_and_skew(self):
        env = self.env
        robot = env.scene["robot"]
        robot.find_bodies = lambda name: ([int(name.endswith("right"))], [])
        centers = torch.tensor([[[0.0, 0.005, 0.102], [0.0, -0.005, 0.102]]]).repeat(4, 1, 1)
        centers[1, :, 2] = 0.126
        centers[2, 1, 1] = 0.005
        orientations = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(4, 2, 1)
        orientations[3] = torch.tensor([0.1, 0.0, 0.0, 0.994987])
        offsets = torch.tensor([[0.06105, -0.02297, -0.0014], [0.06105, 0.02297, -0.0014]])
        robot.data.body_quat_w = State(torch=orientations)
        robot.data.body_pos_w = State(
            torch=self.xyz[:, None] + centers - quat_apply(orientations, offsets.expand_as(centers))
        )
        held = torch.ones(4, dtype=torch.bool)
        with patch.object(board, "opposed_grasp", return_value=held):
            approach, quality, firm = board.board_pad_grip(env, BOARD_SIZE, held, "pads", 400.0)
        self.assertEqual(firm.tolist(), [True, False, False, False])
        self.assertGreater(approach[0], approach[1])
        self.assertGreater(quality[0], quality[1])
        self.assertGreater(quality[1], 0.0)
        self.assertEqual(quality[2:].sum(), 0.0)
        with patch.object(board, "opposed_grasp", return_value=~held):
            _, quality, firm = board.board_pad_grip(env, BOARD_SIZE, held, "pads", 400.0)
        self.assertFalse(firm.any())
        self.assertEqual(quality.sum(), 0.0)

    def test_board_last_second_and_practice_split(self):
        env = self.env
        env._held_started = torch.tensor([False, False, False, True])
        env._bank_started = torch.tensor([True, False, False, False])
        grip = State(
            raw_actions=torch.tensor([[-0.39], [-0.23], [-0.39], [-0.39]]),
            _closed=torch.ones(4, 1, dtype=torch.bool),
            cfg=State(binary_latch_close=0.23),
        )
        env.action_manager = State(get_term=lambda name: grip)
        self.cmd.cfg = State(hold_force_range=(0.01, 400))
        self.cmd._compute_error = lambda: ()
        inside = torch.tensor([False, False, False, True])
        self.cmd._compute_success = lambda: inside
        grasp = board.board_grasp(State(), env)
        env.reward_manager = State(get_term_cfg=lambda name: State(func=grasp))
        held = torch.ones(4)
        seated = torch.ones(4, dtype=torch.bool)
        with (
            patch.object(rewards, "object_held", return_value=held),
            patch.object(rewards, "object_lifted", return_value=torch.ones(4)),
            patch.object(
                board, "board_pad_grip", side_effect=lambda *_: (held.clone(), held * seated, held.bool() & seated)
            ),
        ):

            def measure():
                return env.step_dt * grasp(env, "pads", BOARD_SIZE, extract_height=0.1)

            torch.testing.assert_close(measure(), torch.tensor([1.0, 0.5, 1.0, 0.0]))
            inside.fill_(True)
            for _ in range(29):
                self.assertEqual(measure().sum(), 0.0)
            self.assertFalse(grasp._stable[:3].any())
            measure()
            self.assertTrue(grasp._stable.all())
            self.assertEqual(board.board_hold(env).tolist(), [1, 1, 1, 0])
            held[1] = 0.0
            env.reset_terminated[2] = True
            measure()
            # Reset events already selected the next episode's start when the command resets.
            env._held_started.logical_not_()
            env._bank_started.logical_not_()
            logs = self.finish()
            self.assertAlmostEqual(logs["Metrics/success_rate"], 1 / 3)
            self.assertEqual(logs["Metrics/bank_success_rate"], 1.0)
            self.assertEqual(logs["Metrics/home_success_rate"], 0.0)
            self.assertEqual(logs["Metrics/home_completed_worlds"], 2)
            self.assertEqual(logs["Metrics/practice_success_rate"], 1.0)
            self.assertAlmostEqual(logs["Metrics/success_rate_physical"], 1 / 3)
            self.assertEqual(logs["Metrics/board_reached_goal"], 1.0)
            held[1] = 1.0
            seated[0] = False  # Still clamped at the goal, but slipped onto the tips.
            self.assertEqual(measure().sum(), 0.0)
            self.assertFalse(grasp._stable[0])
            self.assertFalse(grasp._stable[1])
            self.assertEqual(board.board_hold(env).sum(), 0.0)
            seated[0] = True
            for _ in range(29):
                self.assertEqual(measure().sum(), 0.0)
            self.assertFalse(grasp._stable[0])
            self.assertEqual(measure().sum(), 0.0)
            self.assertTrue(grasp._stable[0])

    def test_arm_speed_penalty_measures_only_excess(self):
        self.dq[:, 0] = torch.tensor([0.0, 0.5, -0.6, float("nan")])
        loss = slide.joint_speed_over_l2(self.env, 0.5, State(name="robot", joint_ids=slice(None)))
        torch.testing.assert_close(loss, torch.tensor([0.0, 0.0, 0.01, 0.0]))

    def test_arm_peak_includes_intermediate_and_final_speed_then_clears(self):
        robot = self.env.scene["robot"]
        robot.set_joint_position_target = robot.set_joint_velocity_target = lambda *args, **kwargs: None
        arm = State(
            cfg=State(cmd_vel_cap=0.5, delay_like=None),
            _asset=robot,
            _joint_ids=[0, 1],
            _substep=0,
            _peak_speed=torch.zeros(4, 2),
            _delay_env=None,
            _delay_substeps=0,
            _target=torch.zeros(4, 2),
            _vel=torch.zeros(4, 2),
        )
        self.env.action_manager = State(get_term=lambda name: arm)
        self.dq[:, 2] = 2.0  # Outside the selected arm joints.
        slide.FirmwareJointPositionAction.apply_actions(arm)
        self.dq[0, 0] = -0.8
        slide.FirmwareJointPositionAction.apply_actions(arm)
        self.dq[0, :2] = torch.tensor([0.5, 0.7])
        torch.testing.assert_close(slide.arm_peak_speed_over_l2(self.env), torch.tensor([0.13, 0.0, 0.0, 0.0]))
        arm._substep = 0
        self.dq.zero_()
        slide.FirmwareJointPositionAction.apply_actions(arm)
        self.assertEqual(slide.arm_peak_speed_over_l2(self.env).sum(), 0)

    def test_slide_requires_continuous_placement_and_home(self):
        env = self.env
        delivery = slide.delivery_fsm(State(), env)
        self.q[1, 0] = 0.2
        self.dq[2, 0] = 0.6
        self.vel[3, 0] = 0.06

        def measure():
            return delivery(
                env,
                "object_pose",
                hold_steps=30,
                min_up_cos=0.87,
                max_speed=0.05,
                require_settled=True,
                arm_cfg=State(joint_ids=slice(None)),
            )

        for _ in range(29):
            self.assertEqual(measure().sum(), 0.0)
        self.assertGreater(measure()[0], 12.0)
        self.assertEqual(delivery._stable.tolist(), [True, False, False, False])
        self.assertEqual(self.finish()["Metrics/success_rate"], 0.25)
        self.xyz[0, 0] = 0.08
        self.assertLess(measure()[0], 0.0)
        self.assertEqual(delivery.stage[0], 0)
        logs = self.finish()
        self.assertEqual(logs["Metrics/success_rate"], 0.0)
        self.assertEqual(logs["Metrics/slide_placed"], 0.5)
        self.assertEqual(logs["Metrics/slide_ever_placed"], 0.75)
        self.xyz[0, 0] = 0.0
        for _ in range(29):
            measure()
        self.assertFalse(delivery._stable[0])
        self.assertEqual(measure()[0], 12.0)  # No second placement or retreat bonus.

    def test_partial_resets_do_not_overweight_tiny_batches(self):
        self.env.reset_buf[:] = torch.tensor([True, True, True, False])
        self.cmd.record_delivery(torch.tensor([True, True, False, True]))
        self.assertAlmostEqual(self.finish(torch.tensor([0, 1, 2]))["Metrics/success_rate"], 2 / 3)
        self.env.reset_buf[:] = torch.tensor([False, False, False, True])
        self.cmd.record_delivery(torch.zeros(4, dtype=torch.bool))
        self.assertEqual(self.finish(torch.tensor([3]))["Metrics/success_rate"], 0.5)

    def test_slide_progress_cannot_be_farmed_after_a_pause(self):
        env = self.env
        term = slide.object_goal_progress_on_table(State(), env)

        def measure(x):
            self.xyz[:, 0] = x
            return (env.step_dt * term(env, "object_pose", per_metre=True))[0].item()

        self.assertEqual(measure(0.2), 0.0)
        self.assertAlmostEqual(measure(0.1), 0.1)
        for _ in range(20):
            self.assertEqual(measure(0.2), 0.0)
        self.assertEqual(measure(0.1), 0.0)
        self.assertAlmostEqual(measure(0.09), 0.01)

    def test_best_progress_independent_resets_and_terminal_failure(self):
        env = self.env
        values = torch.zeros(4)
        cfg = State(params={"source": "torch:abs"})
        term = rewards.best_progress(cfg, env)
        term._measure = lambda env: values

        def measure(x):
            values.fill_(x)
            return env.step_dt * term(env, cfg.params["source"], {})

        self.assertEqual(measure(0.25).sum(), 0.0)
        self.assertEqual(measure(0.5).sum(), 1.0)
        self.assertEqual(measure(0.0).sum(), 0.0)
        self.assertEqual(measure(0.5).sum(), 0.0)
        term.reset(torch.tensor([1]))
        env.reset_terminated[2] = True
        torch.testing.assert_close(measure(1.0), torch.tensor([0.5, 0.0, 0.0, 0.5]))


if __name__ == "__main__":
    unittest.main()
