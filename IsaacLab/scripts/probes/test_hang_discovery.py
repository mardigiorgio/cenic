# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for the slow mug-tree rewards. Run with python scripts/probes/test_hang_discovery.py."""

import unittest
from types import SimpleNamespace as State
from unittest.mock import patch

import torch

from isaaclab_tasks.contrib.trossen_mug_tree import standard_hang as hang
from isaaclab_tasks.contrib.trossen_mug_tree import trossen_sim2real_cfg as cfg


class Scene(dict):
    def __init__(self, positions, orientations):
        super().__init__()
        self.env_origins = torch.zeros_like(positions)
        self["object"] = State(
            data=State(
                root_pos_w=State(torch=positions),
                root_quat_w=State(torch=orientations),
                root_lin_vel_w=State(torch=torch.zeros_like(positions)),
            )
        )


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        n = 3
        self.xyz = torch.tensor([[-0.048, 0.110, -0.059]]).repeat(n, 1)
        scene = Scene(self.xyz, torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1))
        self.held = torch.ones(n)
        self.flags = {
            k: torch.zeros(n, dtype=torch.bool) for k in ("command_fault", "physics_diverged", "tree_toppled")
        }
        self.env = State(
            num_envs=n,
            device="cpu",
            scene=scene,
            extras={},
            step_dt=1 / 30,
            termination_manager=State(active_terms=list(self.flags), get_term=self.flags.get),
            reset_terminated=torch.zeros(n, dtype=torch.bool),
            reset_time_outs=torch.zeros(n, dtype=torch.bool),
            _held_started=torch.tensor([False, False, True]),
        )
        self.gate = dict(branch_base_env=(0.0, 0.0, 0.0), branch_axis_env=(0.0, 1.0, 0.0), s_range=(-0.005, 0.1))
        self.term = hang.thread_discovery(State(), self.env)
        self.carry = hang.retained_carry(State(), self.env)
        self.terms = {"progress": State(func=self.term), "lifted": State(func=State(current=self.held))}
        self.env.reward_manager = State(get_term_cfg=self.terms.get)

    def advance(self):
        return self.env.step_dt * self.term(
            self.env,
            **self.gate,
            entry_reward=30.0,
            depth_reward=20.0,
            depth_m=0.02,
        )

    def carry_step(self):
        self.advance()
        return self.env.step_dt * self.carry(
            self.env, branch_radius=0.00455, lift_reward=8.0, alignment_reward=72.0, detour_cost=6.0
        )

    def test_teacher_and_play_start_at_home(self):
        with patch.object(cfg, "_HANG_DISCOVERY", True), patch.object(cfg, "_SLOW_RIG", True):
            for cls in (cfg.TrossenMugHangStdEnvCfg, cfg.TrossenMugHangStdEnvCfg_PLAY):
                task = cls()
                bank = task.events.reset_arm_grasp_bank.params
                self.assertEqual(bank["bank_fraction"], 0.0)
                self.assertIsNone(bank["anchor_pose"])
                self.assertIsNone(bank["home_offset_pose"])
                self.assertFalse(bank["offset_at_target"])
                self.assertIsNone(bank["track_object_xy"])
                self.assertIsNone(task.curriculum.grow_approach)
                self.assertEqual(task.events.reset_held_start.params["fraction"], 0.0)
                self.assertEqual(task.events.reset_held_start.params["trajectory"], [])
                self.assertNotIn("target_pose_env", task.rewards.carry_insert.params)
                self.assertIs(task.rewards.carry_insert.func, hang.retained_carry)
                self.assertIsNone(task.terminations.tree_toppled)
                self.assertIs(task.observations.policy.handle.func, hang.handle_observation)
                self.assertIs(task.rewards.insertion.func, hang.insertion_progress)
                self.assertEqual(task.rewards.progress.params["entry_ramp_m"], 0.006)
                faults = task.rewards.early_termination.params["term_keys"]
                self.assertNotIn("tree_toppled", faults)
                self.assertIn("physics_diverged", faults)
                self.assertIn("robot_abnormal", faults)
                self.assertIsNotNone(task.terminations.time_out)
                self.assertEqual(task.rewards.progress.params["tree_limits"]["max_shift"], cfg.HANG_TREE_SHIFT_LIMIT)
                names = list(vars(task.rewards))
                for first, second in (
                    ("progress", "carry_insert"),
                    ("carry_insert", "insertion"),
                    ("lifted", "progress"),
                    ("progress", "hung"),
                    ("hung", "settling"),
                ):
                    self.assertLess(names.index(first), names.index(second))
                self.assertEqual(task.episode_length_s, 25.0)
                self.assertLess(names.index("hung"), names.index("home_request"))
                self.assertLess(names.index("hung"), names.index("home_progress"))
                self.assertIs(task.rewards.home_request.func, hang.home_request)
                self.assertIs(task.rewards.home_progress.func, hang.home_progress)
                self.assertEqual(task.rewards.hung.params["hold_steps"], 30)
                self.assertEqual(task.rewards.hung.params["home_tol"], 0.2)
                self.assertAlmostEqual(
                    sum(getattr(task.rewards, k).weight for k in ("home_coarse", "home", "home_request")),
                    cfg.HANG_HOME_INCOME,
                )

    def test_no_held_reset_leaves_worlds_untouched(self):
        self.env._held_started.fill_(True)
        with patch.object(hang.std, "reset_held_start") as reset:
            hang.reset_held_start(self.env, torch.tensor([0, 2]), {}, 0.0, [])
            reset.assert_not_called()
        self.assertEqual(self.env._held_started.tolist(), [False, True, False])

    def test_pad_alignment_rewards_straddling_on_either_side(self):
        pads = torch.tensor(
            [
                [[0.025, 0.0, 0.07], [0.050, 0.0, 0.07]],
                [[0.000, -0.050, 0.07], [0.000, -0.025, 0.07]],
                [[0.0375, -0.0125, 0.07], [0.0375, 0.0125, 0.07]],
            ]
        )
        with patch.object(hang.rig_pick, "pad_positions", return_value=pads):
            scores = hang.rim_alignment(self.env, 0.097, 0.04)
            torch.testing.assert_close(scores[:2], torch.ones(2))
            self.assertLess(scores[2], scores[0])
            pads[0, :, 2] += 0.08
            pads[1, :, 1] *= 0.5
            self.assertTrue((hang.rim_alignment(self.env, 0.097, 0.04)[:2] < scores[:2]).all())

    def test_lift_progress_is_continuous_and_requires_a_clamp(self):
        self.env.scene["object"].data.default_root_state = State(torch=torch.zeros(3, 7))
        self.xyz[:, 2] = torch.tensor([0.01, 0.02, 0.06])
        self.held[2] = 0.0
        with patch.object(hang.std, "object_held", return_value=self.held):
            value = hang.best_progress._measures["lifted"](self.env, target_rise=0.04, sensor_name="pads")
        torch.testing.assert_close(value, torch.tensor([0.25, 0.5, 0.0]))

    def test_tipping_is_not_a_lift_and_carry_needs_current_clearance(self):
        mug = self.env.scene["object"].data
        mug.default_root_state = State(torch=torch.zeros(3, 7))
        # A sideways cup on its wall, an inverted cup on its rim, a sideways cup 5 cm clear.
        self.xyz[:, 2] = torch.tensor([0.040, 0.097, 0.090])
        half = 0.5**0.5
        mug.root_quat_w.torch[:] = torch.tensor([[half, 0, 0, half], [1, 0, 0, 0], [0, half, 0, half]])
        lift = hang.best_progress(State(), self.env)
        self.terms["lifted"].func = lift
        with patch.object(hang.std, "object_held", return_value=self.held):
            lift(self.env, "lifted", {"target_rise": 0.04, **cfg._HELD})
            torch.testing.assert_close(lift.current, torch.tensor([0.0, 0.0, 1.0]))
            self.carry_step()
            self.assertEqual((self.carry._credit > 0).tolist(), [False, False, True])
            self.held.zero_()
            lift(self.env, "lifted", {"target_rise": 0.04, **cfg._HELD})
            for _ in range(4):
                self.carry_step()
            self.assertFalse(self.carry._credit.any())

    def test_approach_orders_clearance_and_rejects_grazing(self):
        tip = torch.tensor(hang._LOOP_CENTER_B).repeat(5, 1)
        tip[:, 1] = -0.002
        tip[1, 0] += 0.006  # closer to the edge than the cylinder radius
        tip[2, 0] += 0.020
        axis = torch.tensor([[0.0, 1.0, 0.0]]).repeat(5, 1)
        axis[3] = torch.tensor([1.0, 0.0, 0.0])
        axis[4] *= -1
        tip[4, 1] *= -1
        value = hang.tip_alignment(tip, axis, 0.00455)
        self.assertTrue(torch.isfinite(value).all())
        self.assertTrue(1 >= value[0] > value[1] > value[2] > value[3] >= 0)
        torch.testing.assert_close(value[0], value[4])

    def test_clear_approach_beats_blocked_rim_and_guides_large_misses(self):
        tip = torch.tensor(hang._LOOP_CENTER_B).repeat(5, 1)
        axis = torch.tensor([[0.0, 1.0, 0.0]]).repeat(5, 1)
        tip[:, 1] = torch.tensor([-0.003, -0.020, -0.003, -0.026, -0.026])
        tip[:, 0] += torch.tensor([0.0, 0.0, 0.006, 0.017, 0.027])
        scores = hang.tip_alignment(tip, axis, 0.00455)
        self.assertTrue(scores[0] > scores[1] > scores[2] > scores[3] > scores[4])
        self.assertGreater(float(72 * (scores[3] - scores[4])), 2.0)

    def test_handle_features_are_signed_and_finite_edge_on(self):
        self.xyz[:, 0] = torch.tensor([-0.03, -0.0483, -0.07])
        obs = hang.handle_observation(self.env, **self.gate)
        self.assertEqual(obs.shape, (3, 11))
        self.assertTrue(obs[0, -2] < 0 < obs[2, -2])
        self.assertAlmostEqual(float(obs[1, -2]), 0.0, places=5)
        self.gate["branch_axis_env"] = (1.0, 0.0, 0.0)
        obs = hang.handle_observation(self.env, **self.gate)
        self.assertTrue(torch.isfinite(obs).all())
        self.assertLessEqual(float(obs.abs().max()), 1.0)

    def test_command_feedback_masks_previous_episode(self):
        q = torch.tensor([[0.1, 0.2]]).repeat(3, 1)
        self.env.scene["robot"] = State(data=State(joint_pos=State(torch=q)))
        arm = State(
            _cmd=q + 0.15,
            _cmd_move=torch.full_like(q, -0.25 / 30),
            _cmd_fresh=torch.tensor([False, True, False]),
            _joint_ids=[0, 1],
            cfg=State(cmd_lead=0.3, cmd_vel_cap=0.5),
        )
        self.env.action_manager = State(get_term=lambda name: arm)
        feedback = hang.command_observation(self.env)
        self.assertFalse(feedback[1].any())
        torch.testing.assert_close(feedback[0], torch.tensor([0.5, 0.5, -0.5, -0.5]))
        torch.testing.assert_close(feedback[0], feedback[2])

    def test_carry_and_entry_follow_live_tree_and_environment_origins(self):
        # Each world has the same relative approach, rotated and translated independently.
        origins = torch.tensor([[2.0, 3.0, 0.0], [0.0, 0.0, 0.0], [-4.0, 2.0, 0.0]])
        shifts = torch.tensor([[0.12, -0.05, 0.0], [0.0, 0.0, 0.0], [-0.15, 0.1, 0.0]])
        yaw = torch.tensor([0.5, 0.0, -1.2])
        zeros = torch.zeros_like(yaw)
        rotation = torch.stack((zeros, zeros, (yaw / 2).sin(), (yaw / 2).cos()), dim=1)
        scene = self.env.scene
        scene.env_origins = origins
        scene["object"].data.root_quat_w.torch = rotation
        tree_pos = torch.tensor(cfg.TREE_POS).repeat(3, 1)
        tree_quat = torch.tensor(cfg._yaw_quat_xyzw(cfg.TREE_YAW_DEG)).repeat(3, 1)
        tree = State(
            root_pos_w=State(torch=origins + shifts + hang.quat_apply(rotation, tree_pos)),
            root_quat_w=State(torch=hang.quat_mul(rotation, tree_quat)),
        )
        scene.rigid_objects = {"tree": State(data=tree)}

        def place(y):
            p = torch.tensor([[-0.048, y, -0.059]]).repeat(3, 1)
            self.xyz[:] = origins + shifts + hang.quat_apply(rotation, p)
            self.carry_step()
            return self.carry._credit.clone()

        far = place(0.18)
        obs = hang.handle_observation(self.env, **self.gate)
        torch.testing.assert_close(obs, obs[1].expand_as(obs), atol=2e-5, rtol=1e-5)
        close = place(0.11)
        self.assertTrue((close > far).all())
        torch.testing.assert_close(close, close[1].expand_as(close), atol=1e-4, rtol=1e-5)
        self.assertFalse(self.advance().any())
        self.xyz[:] += hang.quat_apply(rotation, torch.tensor([[0.0, -0.015, 0.0]]).repeat(3, 1))
        torch.testing.assert_close(self.advance(), torch.full((3,), 35.0), atol=0.001, rtol=0.0)
        self.held.zero_()
        for _ in range(4):
            no_support = place(0.11)
        self.assertFalse(no_support.any())

    def test_face_on_matters_at_carry_distance_and_exposed_side_is_better(self):
        tip = torch.tensor(hang._LOOP_CENTER_B).repeat(3, 1)
        tip[:, 1] = torch.tensor([-0.16, -0.16, 0.16])
        axis = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        score = hang.tip_alignment(tip, axis, 0.00455)
        self.assertGreater(score[0] - score[1], 0.1)
        self.assertGreater(score[0], score[2])

    def test_same_endpoint_detour_loses_and_closed_loop_costs_path_length(self):
        self.xyz[:, 1] = 0.26
        self.assertFalse(self.carry_step().any())
        # World zero goes straight. World one approaches on a detour. World two
        # makes a 40 cm square and finishes exactly where it started.
        total = torch.zeros(3)
        for step, (dx, dy) in enumerate(((0.1, 0), (0, -0.1), (-0.1, 0), (0, 0.1))):
            self.xyz[:2, 1] -= 0.03
            self.xyz[1, 0] += 0.05 if step < 2 else -0.05
            self.xyz[2, 0] += dx
            self.xyz[2, 1] += dy
            total += self.carry_step()
        self.assertTrue(total[0] > total[1] > 0)
        self.assertAlmostEqual(total[2].item(), -6.0 * 0.4, places=4)
        self.assertFalse(self.carry_step().any())
        self.carry.reset(torch.tensor([2]))
        self.xyz[2, 0] += 1.0
        self.assertFalse(self.carry_step().any())

    def test_lost_grip_cancels_carry_except_on_branch(self):
        self.held.zero_()
        self.carry_step()
        self.held.fill_(1.0)
        initial = self.carry_step()
        self.assertTrue((initial > 0).all())
        self.held.zero_()
        self.xyz[1, 1] = 0.095  # release on a valid insertion
        self.env.reset_time_outs[2] = True  # unsupported release at the horizon
        change = self.carry_step()
        self.assertEqual(change[0], 0)
        self.assertGreaterEqual(change[1], 0)
        self.assertAlmostEqual(float(change[2] + initial[2]), 0.0, places=4)
        for _ in range(2):
            self.assertFalse(self.carry_step().any())
        lost = self.carry_step()
        self.assertAlmostEqual(float(initial[0] + lost[0]), 0.0, places=4)
        self.assertEqual(lost[1], 0)
        self.assertEqual(self.carry._dropped.tolist(), [True, False, True])
        self.carry.reset()
        self.assertAlmostEqual(self.env.extras["log"]["Metrics/drop_after_lift"], 2 / 3)

    def test_grip_flicker_and_failure(self):
        self.carry_step()
        self.held[:] = 0.0
        for _ in range(3):
            self.assertFalse(self.carry_step().any())
        self.held[:] = 1.0
        self.assertFalse(self.carry_step().any())
        self.env.reset_terminated[0] = True
        cost = self.carry_step()
        self.assertLess(cost[0], 0)
        self.assertFalse(cost[1:].any())
        self.assertFalse(self.carry._dropped.any())

    def test_released_mug_falling_off_loses_support_immediately(self):
        self.held.zero_()
        self.carry_step()
        self.held.fill_(1)
        total = self.carry_step()
        self.held.zero_()
        self.xyz[:, 1] = 0.095
        total += self.carry_step()
        self.assertTrue(self.term.engaged.all())
        self.xyz[:, 1] = 0.11
        total += self.carry_step()
        torch.testing.assert_close(total, torch.zeros(3), atol=2e-5, rtol=0)
        self.assertTrue(self.carry._dropped.all())

    def test_fault_while_hanging_does_not_report_a_drop(self):
        self.carry_step()
        self.xyz[:, 1] = 0.095
        self.held.zero_()
        self.carry_step()
        self.assertTrue(self.term.engaged.all())
        self.env.reset_terminated[1] = self.flags["command_fault"][1] = True
        self.carry_step()
        self.assertFalse(self.carry._dropped.any())
        self.assertEqual(self.carry._credit.tolist(), [80.0, 0.0, 80.0])

    def test_practice_starts_are_outside_the_tip(self):
        states = cfg._approach_starts()
        pose = torch.tensor([st["object_pose"] for st in states])
        scene = Scene(pose[:, :3], pose[:, 3:])
        inside, station, _, _ = hang.handle_crossing(State(scene=scene), **cfg._STD_GATE)
        self.assertFalse(inside.any())
        self.assertGreater(float(station.min()) - cfg.HANG_BRANCH_TIP, 0.003)
        self.assertLess(float(station.min()) - cfg.HANG_BRANCH_TIP, 0.004)
        torch.testing.assert_close(pose[:, 3:].norm(dim=1), torch.ones(len(states)))

    def test_no_seed_tree_sweep_or_near_miss_credit(self):
        self.xyz[0, 1] = 0.09  # already threaded
        self.xyz[2, 0] = -0.07  # branch outside opening
        self.assertFalse(self.advance().any())
        self.gate["branch_base_env"] = (0.0, 0.02, 0.0)  # sweep the branch onto stationary mugs
        self.xyz[2, 1] -= 0.02
        self.assertFalse(self.advance().any())
        self.assertEqual(self.term.threaded_now.tolist(), [True, True, False])
        self.assertFalse(self.term.inserted.any())

    def test_entry_depth_reversal_and_partial_reset(self):
        self.advance()
        self.xyz[:, 1] = 0.095
        torch.testing.assert_close(self.advance(), torch.full((3,), 35.0))
        self.assertFalse(self.advance().any())
        self.xyz[:, 1] = 0.11
        torch.testing.assert_close(self.advance(), torch.full((3,), -35.0))
        self.term.reset(torch.tensor([1]))
        self.xyz[:, 1] = 0.07
        torch.testing.assert_close(self.advance(), torch.tensor([50.0, 0.0, 50.0]))
        self.assertFalse(self.advance().any())

    def test_graze_has_small_reversible_credit(self):
        self.gate["entry_ramp_m"] = 0.006
        self.advance()
        self.xyz[:, 1] = torch.tensor([0.0999, 0.097, 0.088])
        entry = self.advance()
        torch.testing.assert_close(entry, torch.tensor([0.6, 18.0, 42.0]), atol=0.001, rtol=0)
        self.assertFalse(self.advance().any())
        self.xyz[:, 1] = 0.11
        torch.testing.assert_close(self.advance(), -entry)
        self.assertFalse(self.term.depth_m.any())
        self.assertFalse(self.term.support.any())

    def test_insertion_rewards_first_improvement_only_and_requires_release(self):
        self.gate["entry_ramp_m"] = 0.006
        self.terms["carry_insert"] = State(func=self.carry)
        reward = hang.insertion_progress(State(), self.env)
        grip = State(
            cfg=State(binary=True, binary_latch=0.65),
            raw_actions=torch.full((3, 2), -0.65),
            _closed=torch.ones(3, 1, dtype=torch.bool),
        )
        self.env.action_manager = State(get_term=lambda name: grip)
        pad_force = torch.ones(3, 2)

        def step():
            self.carry_step()
            with patch.object(hang, "_pad_force_mags", return_value=pad_force):
                return reward(self.env, "pads", 0.01, 0.012, (30.0, 36.0, 24.0)) * self.env.step_dt

        total = step()
        self.assertFalse(step().any())
        self.flags["tree_toppled"][1] = True
        self.xyz[:2, 1] = 0.085
        total += step()
        self.assertAlmostEqual(float(total[0]), 66.0, places=4)
        self.assertLess(float(total[1]), 30.0)
        self.flags["tree_toppled"][1] = False
        total += step()
        self.assertAlmostEqual(float(total[1]), 66.0, places=4)
        grip.raw_actions.zero_()
        torch.testing.assert_close(step(), torch.tensor([3.0, 3.0, 0.0]))
        grip._closed.zero_()
        torch.testing.assert_close(step(), torch.tensor([9.0, 9.0, 0.0]))
        self.held.zero_()
        pad_force.zero_()
        torch.testing.assert_close(step(), torch.tensor([12.0, 12.0, 0.0]))
        self.assertFalse(step().any())
        self.xyz[:, 1] = 0.11
        self.held.fill_(1.0)
        self.assertFalse(step().any())
        self.xyz[:2, 1] = 0.085
        self.assertFalse(step().any())
        reward.reset(torch.tensor([0]))
        torch.testing.assert_close(step(), torch.tensor([90.0, 0.0, 0.0]))
        reward.reset()
        self.assertAlmostEqual(self.env.extras["log"]["Metrics/deep_entry"], 2 / 3)
        self.assertAlmostEqual(self.env.extras["log"]["Metrics/released_on_branch"], 2 / 3)

    def test_gripper_feedback_continues_past_a_noisy_maximum_and_cannot_be_farmed(self):
        self.terms["carry_insert"] = State(func=self.carry)
        reward = hang.insertion_progress(State(), self.env)
        grip = State(
            cfg=State(binary=True, binary_latch=0.65),
            raw_actions=torch.full((3, 2), 0.6),
            _closed=torch.ones(3, 1, dtype=torch.bool),
        )
        self.env.action_manager = State(get_term=lambda name: grip)
        force = torch.ones(3, 2)

        def score():
            with patch.object(hang, "_pad_force_mags", return_value=force):
                return reward(self.env, "pads", 0.01, 0.012, (0.0, 0.0, 0.0), opening_reward=48.0) * self.env.step_dt

        self.assertFalse(score().any())
        self.term.engaged.fill_(True)
        self.term.depth_m[:] = torch.tensor([0.001, 0.012, 0.020])
        self.term.tree_outside[1] = True
        self.env.reset_terminated[2] = True
        self.assertFalse(score().any())
        self.assertTrue((reward._release_remaining == 1).all())
        self.term.tree_outside.zero_()
        self.env.reset_terminated.zero_()
        self.term.depth_m.fill_(0.014)
        total = score()
        grip.raw_actions[:, :] = torch.tensor([[-0.25], [0.0], [0.25]])
        feedback = score()
        self.assertTrue(0.0 < feedback[0] < feedback[1] < feedback[2])
        total += feedback
        grip._closed[0] = False
        force[0].zero_()
        total += score()
        self.assertEqual(reward._release_remaining[0], 0)
        for _ in range(200):
            total += score()
        self.assertTrue((total <= 48.0).all())
        self.assertGreater(total[0], total[2])
        self.assertLess(total[2], 0.65 * 48.0)
        self.assertEqual(score()[0], 0)
        reward.reset(torch.tensor([0]))
        self.assertAlmostEqual(float(score()[0]), 48.0, places=4)
        self.assertFalse((reward._release_remaining > 0.001).any())

    def test_recent_grip_required(self):
        self.advance()
        self.held[:] = 0
        for _ in range(4):
            self.advance()
        self.xyz[:, 1] = 0.09
        self.assertFalse(self.advance().any())

    def setup_recovery(self):
        # Keep the crossing geometry controlled while moving an independently measured tree.
        self.env.termination_manager.active_terms.remove("tree_toppled")
        del self.flags["tree_toppled"]
        self.env.termination_manager.get_term = self.flags.__getitem__
        tree = State(
            root_pos_w=State(torch=torch.tensor([[0.3, -0.2, 0.02]]).repeat(3, 1)),
            root_quat_w=State(torch=torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(3, 1)),
        )
        self.env.scene["tree"] = State(data=tree)
        self.gate["tree_limits"] = {"max_tilt": 0.17, "max_shift": 0.05}
        self.term = hang.thread_discovery(State(params=self.gate), self.env)
        self.terms["progress"].func = self.term
        return tree.root_pos_w.torch, tree.root_quat_w.torch

    def test_recoverable_tree_bump_defers_credit_and_restarts_hold(self):
        p, q = self.setup_recovery()
        task = hang.hung_released(State(params={"require_entry": True}), self.env)
        gate = {k: v for k, v in self.gate.items() if k != "tree_limits"}

        def hung():
            return task(self.env, "pads", "tree", 0.01, 0.25, 0.17, 3, **gate, require_entry=True)

        def forces(env, name):
            return torch.zeros(3, 2) if name == "pads" else torch.ones(3, 1)

        self.carry_step()
        before = self.carry._credit.clone()
        p[0, 0] += 0.055
        q[1] = torch.tensor([0.1, 0.0, 0.0, 0.99**0.5])
        self.xyz[:, 1] = 0.095
        with patch.object(hang, "_pad_force_mags", forces):
            torch.testing.assert_close(self.advance(), torch.tensor([0.0, 0.0, 35.0]))
            self.carry_step()
            torch.testing.assert_close(self.carry._credit[:2], before[:2])
            self.assertTrue(self.term.engaged.all())
            self.assertFalse(self.env.reset_terminated.any())
            self.held.zero_()
            for _ in range(3):
                self.assertFalse(self.advance().any())
                result = hung()
            self.assertEqual(result.tolist(), [0.0, 0.0, 1.0])
            p[0, 0] -= 0.055
            q[1] = q[2]
            torch.testing.assert_close(self.advance(), torch.tensor([35.0, 35.0, 0.0]))
            for _ in range(2):
                self.assertEqual(hung().tolist(), [0.0, 0.0, 1.0])
                self.assertFalse(self.advance().any())
            self.assertTrue(hung().all())
            p[2, 0] += 0.06
            self.advance()
            self.assertEqual(hung().tolist(), [1.0, 1.0, 0.0])
        task.reset()
        log = self.env.extras["log"]
        self.assertEqual(log["Metrics/tree_limit_exceeded"], 1.0)
        self.assertEqual(log["Metrics/tree_recovered"], 1.0)
        self.assertEqual(log["Metrics/thread_then_topple"], 1.0)
        self.assertEqual(log["Metrics/slide_limit_after_entry"], 0.5)
        self.assertEqual(log["Metrics/tilt_limit_after_entry"], 0.5)
        self.assertEqual(log["Metrics/practice_slide_limit_after_entry"], 1.0)
        self.assertEqual(log["Metrics/practice_tilt_limit_after_entry"], 0.0)
        self.assertEqual(log["Metrics/practice_tree_recovered"], 0.0)

    def test_new_placement_is_relative_to_each_world_reset(self):
        p, _ = self.setup_recovery()
        p[:, 0] += 0.08
        self.advance()
        self.assertTrue(self.term.tree_outside.all())
        self.term.reset(torch.tensor([1]))
        self.advance()
        self.assertEqual(self.term.tree_outside.tolist(), [True, False, True])

    def test_topple_on_entry_and_faults(self):
        self.advance()
        self.xyz[:, 1] = 0.095
        self.env.reset_terminated[:] = True
        self.flags["tree_toppled"][:] = True
        self.flags["physics_diverged"][1] = True
        self.flags["command_fault"][2] = True
        self.assertFalse(self.advance().any())
        self.assertFalse(self.term.engaged.any())
        self.assertFalse(self.term.inserted.any())
        self.term.reset()
        self.assertEqual(self.term.entered_now.tolist(), [True, False, False])
        self.assertFalse(self.term.inserted.any())

    def test_delayed_topple_forfeits_entry_and_depth_only_in_failed_world(self):
        self.advance()
        self.xyz[:, 1] = 0.095
        initial = self.advance()
        self.env.reset_terminated[1] = self.flags["tree_toppled"][1] = True
        torch.testing.assert_close(initial + self.advance(), torch.tensor([35.0, 0.0, 35.0]))
        self.assertEqual(self.term.engaged.tolist(), [True, False, True])

    def test_withdrawal_requires_a_fresh_entry(self):
        self.advance()
        self.xyz[:, 1] = 0.095
        self.advance()
        self.assertTrue(self.term.engaged.all())
        self.held[:] = 0.0
        self.xyz[:, 1] = 0.12
        self.advance()
        self.xyz[:, 1] = 0.095
        self.advance()
        self.assertTrue(self.term.inserted.all())
        self.assertFalse(self.term.engaged.any())

    def test_settling_requires_release_support_and_a_new_streak(self):
        task = hang.hung_released(State(params={"require_entry": True}), self.env)
        term = hang.settle_progress(State(), self.env)
        self.terms["hung"] = State(func=task, params={"hold_steps": 4})
        pads = torch.zeros(3, 2)
        support = torch.ones(3, 1)
        pads[1, 0] = 0.02
        support[2, 0] = 0.0

        def step():
            self.advance()
            task(self.env, "pads", "tree", 0.01, 0.25, 0.17, 4, **self.gate, require_entry=True)
            return self.env.step_dt * term(self.env, "hung")

        with (
            patch.object(hang, "_pad_force_mags", side_effect=lambda env, name: pads if name == "pads" else support),
            patch.object(hang, "tree_tilt", return_value=torch.zeros(3)),
        ):
            step()
            self.xyz[:, 1] = 0.095
            self.held[:] = 0.0
            torch.testing.assert_close(step(), torch.tensor([0.25, 0.0, 0.0]))
            pads[0, 0] = 1.0
            self.assertFalse(step().any())
            pads[0, 0] = 0.0
            self.assertFalse(step().any())
            torch.testing.assert_close(step(), torch.tensor([0.25, 0.0, 0.0]))
            self.assertFalse(task._succeeded.any())
            self.assertFalse(task._home_stable.any())

    def test_settling_is_bounded_for_both_windows_and_resets_per_world(self):
        counts = torch.tensor([0.0, 30.0, 30.0])
        home = torch.tensor([0.0, 0.0, 30.0])
        term = hang.settle_progress(State(), self.env)
        state = State(func=State(_count=counts, _home_count=home), params={"hold_steps": 30})
        self.env.reward_manager.get_term_cfg = lambda name: state

        def step():
            return term(self.env, "hung") * self.env.step_dt

        torch.testing.assert_close(step(), torch.tensor([0.0, 1.0, 2.0]))
        counts += 30
        home += 30
        torch.testing.assert_close(step(), torch.tensor([2.0, 1.0, 0.0]))
        self.assertFalse(step().any())
        term.reset(torch.tensor([1, 2]))
        self.env.reset_terminated[2] = True
        torch.testing.assert_close(step(), torch.tensor([0.0, 2.0, 0.0]))

    def test_only_sustained_final_hangs_count_and_sources_stay_separate(self):
        task = hang.hung_released(State(params={"require_entry": True}), self.env)
        self.env.scene["robot"] = State(
            data=State(
                joint_pos=State(torch=torch.zeros(3, 1)),
                default_joint_pos=State(torch=torch.zeros(3, 1)),
            )
        )

        def step():
            self.advance()
            return task(
                self.env,
                "pads",
                "tree",
                0.01,
                0.25,
                0.17,
                30,
                **self.gate,
                require_entry=True,
                home_cfg=State(name="robot", joint_ids=[0]),
            )

        def forces(env, name):
            return torch.zeros(3, 2) if name == "pads" else torch.ones(3, 1)

        with (
            patch.object(hang, "_pad_force_mags", forces),
            patch.object(hang, "tree_tilt", return_value=torch.zeros(3)),
        ):
            step()
            self.xyz[:, 1] = 0.095
            self.held[:] = 0  # drop contact on the entry step
            for _ in range(29):
                self.assertFalse(step().any())
            self.assertTrue(step().all())
            self.env.reset_terminated[0] = self.flags["tree_toppled"][0] = True
            self.xyz[1, 1] = 0.12  # dropped after initially hanging
            self.assertEqual(step().tolist(), [0.0, 0.0, 1.0])
        self.env._held_started.logical_not_()  # reset events have selected the next episodes
        self.term.reset()
        task.reset()
        log = self.env.extras["log"]
        self.assertEqual(log["Metrics/thread_attempt"], 1.0)
        self.assertEqual(log["Metrics/thread_then_topple"], 0.5)
        self.assertEqual(log["Metrics/hang_success"], 0.0)
        self.assertEqual(log["Metrics/hung_and_home"], 0.0)
        self.assertEqual(log["Metrics/practice_hang_success"], 1.0)
        self.assertEqual(log["Metrics/practice_hung_and_home"], 1.0)

    def test_home_request_scores_scaled_arm_targets_only_during_stable_hang(self):
        home = torch.tensor([[1.2, 0.04, -0.7]]).repeat(3, 1)
        self.env.scene["robot"] = State(data=State(default_joint_pos=State(torch=home)))
        stable = torch.tensor([True, True, True])
        self.terms["hung"] = State(func=State(_stable=stable))
        actions = torch.tensor([[0.4, -0.7], [0.4, -0.15], [0.4, 0.4]])
        arm = State(
            raw_actions=actions.clone(),
            _scale=torch.tensor([0.5, 1.0]),
            _offset=torch.tensor([1.0, 0.0]),
            _asset=self.env.scene["robot"],
            _joint_ids=[0, 2],
        )
        self.env.action_manager = State(get_term=lambda name: arm)

        def score():
            return hang.home_request(self.env, "hung", "arm_action", 0.55)

        torch.testing.assert_close(score(), torch.tensor([1.0, 0.5, 0.2]))
        torch.testing.assert_close(arm.raw_actions, actions)
        stable[0] = False
        self.env.reset_terminated[1] = True
        arm.raw_actions[2, 0] = torch.nan
        self.assertFalse(score().any())

    def test_home_progress_uses_measured_improvements_without_latch_or_reentry_bonus(self):
        stable = torch.tensor([False, False, False])
        distance = torch.tensor([2.0, 0.0, 1.0])
        self.terms["hung"] = State(func=State(_stable=stable, home_distance=distance))
        progress = hang.home_progress(State(), self.env)

        def step():
            return progress(self.env, "hung", 4.0) * self.env.step_dt

        self.assertFalse(step().any())
        stable.fill_(True)
        self.assertFalse(step().any())
        distance[:] = 0.5
        torch.testing.assert_close(step(), torch.tensor([0.375, 0.0, 0.125]))
        distance[:] = 1.5
        self.assertFalse(step().any())
        stable.zero_()
        distance.zero_()
        self.assertFalse(step().any())
        stable.fill_(True)
        self.env.reset_terminated[2] = True
        progress.reset(torch.tensor([0]))
        torch.testing.assert_close(step(), torch.zeros(3))
        self.env.reset_terminated.zero_()
        torch.testing.assert_close(step(), torch.tensor([0.0, 0.0, 0.125]))
        self.assertFalse(step().any())

    def test_home_hold_needs_all_six_measured_joints_for_thirty_consecutive_steps(self):
        task = hang.hung_released(State(params={"require_entry": True}), self.env)
        joints = torch.zeros(3, 8)
        self.env.scene["robot"] = State(
            data=State(joint_pos=State(torch=joints), default_joint_pos=State(torch=torch.zeros_like(joints)))
        )
        self.term.engaged.fill_(True)
        joints[:, 6:] = 1.0  # the carriages are outside the six-arm-joint norm
        joints[1, :6] = 0.1  # each joint is close, but the combined error exceeds 0.2
        joints[2, 0] = 0.2

        def step():
            task(
                self.env,
                "pads",
                "tree",
                0.01,
                0.25,
                0.17,
                30,
                **self.gate,
                require_entry=True,
                home_cfg=State(name="robot", joint_ids=list(range(6))),
            )

        def forces(env, name):
            return torch.zeros(3, 2) if name == "pads" else torch.ones(3, 1)

        with (
            patch.object(hang, "_pad_force_mags", forces),
            patch.object(hang, "tree_tilt", return_value=torch.zeros(3)),
        ):
            for _ in range(30):
                step()
            self.assertTrue(task._stable.all())
            self.assertEqual(task._home_stable.tolist(), [True, False, False])
            joints[:, :6] = 0.0
            for _ in range(29):
                step()
            self.assertEqual(task._home_stable.tolist(), [True, False, False])
            self.term.tree_outside[1] = True
            step()
            self.assertEqual(task._home_stable.tolist(), [True, False, True])

    def test_progress_cannot_be_farmed(self):
        term = hang.best_progress(State(), self.env)
        term._measures = {"grasp": lambda env: self.held}

        def step(value):
            self.held.fill_(value)
            return term(self.env, "grasp", {}) * self.env.step_dt

        self.assertFalse(step(0.3).any())
        torch.testing.assert_close(step(0.8), torch.full((3,), 0.5))
        self.assertFalse(step(0.8).any())
        self.assertFalse(step(0.0).any())
        term.reset(torch.tensor([0]))
        torch.testing.assert_close(step(1.0), torch.tensor([0.0, 0.2, 0.2]))

    def test_tree_motion_cost_is_bounded_and_resets(self):
        term = hang.discovery_tree_motion(State(params={"asset_name": "object"}, weight=-400.0), self.env)

        def charge():
            return self.env.step_dt * 400.0 * term(self.env, "object", max_cost=20.0)

        term.reset()
        self.xyz[:, 0] += 0.001
        first = charge()
        self.assertTrue(((first > 0.39) & (first < 0.4)).all())
        self.xyz[:, 0] += 1.0
        torch.testing.assert_close(first + charge(), torch.full((3,), 20.0))
        term.reset(torch.tensor([0]))
        self.xyz[:, 0] += 0.001
        torch.testing.assert_close(charge(), torch.tensor([first[0], 0.0, 0.0]), atol=2e-5, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
