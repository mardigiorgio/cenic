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
            _held_started=torch.tensor([False, False, True]),
        )
        self.gate = dict(branch_base_env=(0.0, 0.0, 0.0), branch_axis_env=(0.0, 1.0, 0.0), s_range=(-0.005, 0.1))
        self.term = hang.thread_discovery(State(), self.env)
        self.env.reward_manager = State(get_term_cfg=lambda name: State(func=self.term))
        mock = patch.object(hang.std, "object_lifted_held", return_value=self.held)
        mock.start()
        self.addCleanup(mock.stop)

    def advance(self):
        return self.env.step_dt * self.term(
            self.env,
            **self.gate,
            sensor_name="pads",
            threshold=0.01,
            gate="clamp",
            entry_reward=30.0,
            depth_reward=20.0,
            depth_m=0.02,
        )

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
        self.assertFalse(self.advance().any())
        self.term.reset(torch.tensor([1]))
        self.xyz[:, 1] = 0.07
        torch.testing.assert_close(self.advance(), torch.tensor([15.0, 0.0, 15.0]))
        self.assertFalse(self.advance().any())

    def test_recent_grip_required(self):
        self.advance()
        self.held[:] = 0
        for _ in range(4):
            self.advance()
        self.xyz[:, 1] = 0.09
        self.assertFalse(self.advance().any())

    def test_topple_on_entry_and_faults(self):
        self.advance()
        self.xyz[:, 1] = 0.095
        self.env.reset_terminated[:] = True
        self.flags["tree_toppled"][:] = True
        self.flags["physics_diverged"][1] = True
        self.flags["command_fault"][2] = True
        torch.testing.assert_close(self.advance(), torch.tensor([35.0, 0.0, 0.0]))
        self.term.reset()
        self.assertEqual(self.term.entered_now.tolist(), [True, False, False])
        self.assertFalse(self.term.inserted.any())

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
