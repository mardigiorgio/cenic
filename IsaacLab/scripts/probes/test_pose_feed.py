# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Checks of :mod:`pose_feed` against a stand-in environment whose true poses are known in closed form.

The stand-in builds its observation with its own history (a list of past frames per world, refilled at a reset), so
nothing here reuses the feed's bookkeeping. Each check constrains what the feed delivers by a property the asked
corruption must have: a clean feed changes nothing; an offset has exactly the asked size and is constant within an
episode; a delay of d steps on a pose that moves at a constant velocity is an error of d steps of travel; a lower
rate changes the delivered pose only on its own steps; and so on. Run: ``python scripts/probes/test_pose_feed.py``.
"""

from __future__ import annotations

import math

import torch

torch.set_num_threads(2)

from pose_feed import PoseFeed

import isaaclab.utils.math as math_utils

HIST = 5
N = 4096
STEP_DT = 1.0 / 30.0
# joint block, object position, object orientation, goal pose, tail block
LAYOUT = (
    ("joint_pos", 6),
    ("object_position", 3),
    ("object_orientation", 4),
    ("target_object_position", 7),
    ("actions", 7),
)


class _Manager:
    active_terms = {"policy": [name for name, _ in LAYOUT]}
    group_obs_term_dim = {"policy": [(width * HIST,) for _, width in LAYOUT]}


class _Env:
    """Worlds whose object moves at a constant velocity and turns at a constant rate, with episodes of random length."""

    def __init__(self, n=N, seed=0, episode_steps=(20, 60)):
        self.num_envs, self.device, self.step_dt = n, "cpu", STEP_DT
        self.observation_manager = _Manager()
        self._gen = torch.Generator().manual_seed(seed)
        self._span = episode_steps
        self.common_step_counter = 0
        self.episode_length_buf = torch.zeros(n, dtype=torch.long)
        self._limit = torch.randint(*episode_steps, (n,), generator=self._gen)
        self.velocity = 0.01 * torch.randn(n, 3, generator=self._gen)  # metres per control step
        self.spin = 0.02 * torch.randn(n, 3, generator=self._gen)  # rotation vector per control step
        self.goal_velocity = 0.004 * torch.randn(n, 3, generator=self._gen)
        self._start = torch.randn(n, 3, generator=self._gen)
        self._frames = [[] for _ in LAYOUT]
        self._refill(torch.ones(n, dtype=torch.bool))

    def _quat(self, steps):
        rotvec = self.spin * steps.unsqueeze(-1)
        angle = torch.linalg.vector_norm(rotvec, dim=-1)
        axis = rotvec / angle.clamp(min=1e-12).unsqueeze(-1)
        axis = torch.where((angle > 1e-12).unsqueeze(-1), axis, torch.tensor([1.0, 0.0, 0.0]))
        return math_utils.quat_unique(math_utils.quat_from_angle_axis(angle, axis))

    def truth(self):
        steps = self.episode_length_buf.float()
        position = self._start + self.velocity * steps.unsqueeze(-1)
        goal = torch.cat(
            [2.0 * self._start + self.goal_velocity * steps.unsqueeze(-1), self._quat(0.5 * steps)], dim=-1
        )
        return position, self._quat(steps), goal

    def _frame(self):
        position, quat, goal = self.truth()
        steps = self.episode_length_buf.float().unsqueeze(-1)
        return [steps.expand(-1, 6) * 0.1, position, quat, goal, steps.expand(-1, 7) * -0.3]

    def _refill(self, mask):
        frame = self._frame()
        for i, value in enumerate(frame):
            if not self._frames[i]:
                self._frames[i] = [value.clone() for _ in range(HIST)]
            for past in self._frames[i]:
                past[mask] = value[mask]

    def observation(self):
        return torch.cat([torch.stack(frames, dim=1).reshape(self.num_envs, -1) for frames in self._frames], dim=-1)

    def step(self):
        self.common_step_counter += 1
        self.episode_length_buf += 1
        done = self.episode_length_buf >= self._limit
        self.episode_length_buf[done] = 0
        self._limit[done] = torch.randint(*self._span, (int(done.sum()),), generator=self._gen)
        frame = self._frame()
        for i, value in enumerate(frame):
            self._frames[i] = self._frames[i][1:] + [value.clone()]
        self._refill(done)
        return done


def _blocks(obs):
    out, start = {}, 0
    for name, width in LAYOUT:
        out[name] = obs[:, start : start + width * HIST].reshape(obs.shape[0], HIST, width)
        start += width * HIST
    return out


def _run(steps=200, **settings):
    env = _Env()
    feed = PoseFeed(env, **settings)
    rows = []
    for _ in range(steps):
        obs = env.observation()
        fed = feed.apply(obs)
        rows.append((env.episode_length_buf.clone(), _blocks(obs), _blocks(fed)))
        env.step()
    return env, feed, rows


def test_clean_feed_changes_nothing():
    _, feed, rows = _run(200, goal=True)
    for _, obs, fed in rows:
        for name in obs:
            assert torch.equal(obs[name], fed[name]), name
    report = feed.report()
    assert report["object"]["identity_max_abs"] == 0.0 and report["goal"]["identity_max_abs"] == 0.0
    assert report["object"]["clean"] and report["goal"]["clean"]


def test_other_terms_pass_through_and_zeroed_terms_are_zero():
    _, _, rows = _run(100, noise_m=0.01, noise_rad=0.05, bias_m=0.02, delay_steps=2, zero_terms=("actions",))
    nonzero_before = 0.0
    for _, obs, fed in rows:
        assert torch.equal(obs["joint_pos"], fed["joint_pos"])
        assert torch.equal(obs["target_object_position"], fed["target_object_position"])  # goal not measured here
        assert float(fed["actions"].abs().max()) == 0.0
        nonzero_before = max(nonzero_before, float(obs["actions"].abs().max()))
    assert nonzero_before > 0.0  # the zeroed term carried values


def test_offset_has_the_asked_size_and_holds_for_the_episode():
    bias_m, bias_rad = 0.013, 0.21
    _, _, rows = _run(150, bias_m=bias_m, bias_rad=bias_rad)
    previous = None
    held, changed = 0, 0
    for age, obs, fed in rows:
        offset = fed["object_position"][:, -1] - obs["object_position"][:, -1]
        assert torch.allclose(torch.linalg.vector_norm(offset, dim=-1), torch.full((N,), bias_m), atol=1e-5)
        angle = math_utils.quat_error_magnitude(fed["object_orientation"][:, -1], obs["object_orientation"][:, -1])
        assert torch.allclose(angle, torch.full((N,), bias_rad), atol=2e-3)
        if previous is not None:
            same = age > 0
            assert torch.allclose(offset[same], previous[same], atol=1e-5)
            held += int(same.sum())
            changed += int((torch.linalg.vector_norm(offset - previous, dim=-1)[~same] > 1e-4).sum())
        previous = offset
    assert held > 0 and changed > 0  # the offset is redrawn at a reset


def test_white_noise_has_the_asked_spread_and_no_offset():
    sigma_m, sigma_rad = 0.004, 0.03
    _, feed, rows = _run(120, noise_m=sigma_m, noise_rad=sigma_rad)
    errors = torch.cat([fed["object_position"][:, -1] - obs["object_position"][:, -1] for _, obs, fed in rows])
    count = errors.shape[0]
    assert abs(float(errors.std(dim=0).mean()) / sigma_m - 1.0) < 0.01
    assert float(errors.mean(dim=0).abs().max()) < 5.0 * sigma_m / math.sqrt(count)
    # consecutive samples are independent: the lag-one correlation of a world's error is zero
    series = torch.stack([fed["object_position"][:, -1, 0] - obs["object_position"][:, -1, 0] for _, obs, fed in rows])
    lag = float((series[1:] * series[:-1]).mean() / series.var())
    assert abs(lag) < 0.01
    angles = torch.cat(
        [
            math_utils.quat_error_magnitude(fed["object_orientation"][:, -1], obs["object_orientation"][:, -1])
            for _, obs, fed in rows
        ]
    )
    # the length of a three-axis Gaussian rotation vector has mean sigma * sqrt(8 / pi)
    assert abs(float(angles.mean()) / (sigma_rad * math.sqrt(8.0 / math.pi)) - 1.0) < 0.01
    delivered = feed.report()["object"]["delivered_position_error_rms_per_axis_m"]
    assert all(abs(x / sigma_m - 1.0) < 0.02 for x in delivered)


def test_delay_is_that_many_steps_of_travel():
    delay = 3
    env, _, rows = _run(150, delay_steps=delay, goal=True)
    for age, obs, fed in rows:
        lag = torch.clamp(age, max=delay).float().unsqueeze(-1)  # an episode has no pose older than its first
        error = fed["object_position"][:, -1] - obs["object_position"][:, -1]
        assert torch.allclose(error, -lag * env.velocity, atol=1e-5)
        error = fed["target_object_position"][:, -1, :3] - obs["target_object_position"][:, -1, :3]
        assert torch.allclose(error, -lag * env.goal_velocity, atol=1e-5)
        angle = math_utils.quat_error_magnitude(fed["object_orientation"][:, -1], obs["object_orientation"][:, -1])
        assert torch.allclose(angle, lag.squeeze(-1) * torch.linalg.vector_norm(env.spin, dim=-1), atol=2e-3)


def test_lower_rate_updates_only_on_its_own_steps():
    env, feed, rows = _run(150, rate_hz=10.0)
    assert feed.every == 3
    for age, obs, fed in rows:
        stale = (age % 3).float().unsqueeze(-1)
        error = fed["object_position"][:, -1] - obs["object_position"][:, -1]
        assert torch.allclose(error, -stale * env.velocity, atol=1e-5)


def test_history_holds_the_last_deliveries_oldest_first():
    env, _, rows = _run(150, rate_hz=10.0, delay_steps=1, bias_m=0.01)
    window = []
    for age, _, fed in rows:
        newest = fed["object_position"][:, -1]
        window = (window + [newest])[-HIST:]
        for back in range(1, len(window)):
            inside = age >= back  # older frames of this episode; at a reset the whole history is the first delivery
            assert torch.equal(fed["object_position"][:, -1 - back][inside], window[-1 - back][inside])
        first = age == 0
        assert torch.equal(fed["object_position"][first], newest[first].unsqueeze(1).expand(-1, HIST, -1))


def test_dropout_loses_the_asked_share():
    share = 0.4
    env, _, rows = _run(200, dropout=share)
    fresh_steps, updated = 0, 0
    for age, obs, fed in rows:
        live = age > 0  # the first measurement of an episode is never lost
        moving = torch.linalg.vector_norm(env.velocity, dim=-1) > 1e-4
        hit = torch.linalg.vector_norm(fed["object_position"][:, -1] - obs["object_position"][:, -1], dim=-1) < 1e-6
        fresh_steps += int((live & moving).sum())
        updated += int((hit & live & moving).sum())
        assert bool(hit[~live].all())  # an episode's first measurement always arrives
    assert abs(updated / fresh_steps - (1.0 - share)) < 0.01


def test_first_only_freezes_the_pose_at_the_episode_start():
    env, _, rows = _run(150, first_only=True, goal=True, goal_first_only=True)
    for age, obs, fed in rows:
        travelled = age.float().unsqueeze(-1)
        error = fed["object_position"][:, -1] - obs["object_position"][:, -1]
        assert torch.allclose(error, -travelled * env.velocity, atol=1e-4)
        error = fed["target_object_position"][:, -1, :3] - obs["target_object_position"][:, -1, :3]
        assert torch.allclose(error, -travelled * env.goal_velocity, atol=1e-4)


def test_goal_corruption_leaves_the_object_alone():
    _, _, rows = _run(80, goal=True, goal_bias_m=0.02, goal_noise_m=0.003)
    for _, obs, fed in rows:
        assert torch.equal(obs["object_position"], fed["object_position"])
        assert torch.equal(obs["object_orientation"], fed["object_orientation"])
        offset = fed["target_object_position"][:, -1, :3] - obs["target_object_position"][:, -1, :3]
        assert float(torch.linalg.vector_norm(offset, dim=-1).mean()) > 0.015
        assert torch.equal(obs["target_object_position"][:, -1, 3:], fed["target_object_position"][:, -1, 3:])


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"[pose-feed-test] pass: {test.__name__}", flush=True)
    print(f"[pose-feed-test] ALL PASS ({len(tests)})", flush=True)
