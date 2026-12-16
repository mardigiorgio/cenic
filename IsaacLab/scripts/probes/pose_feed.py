# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The poses a policy observes, replaced by what a perception step would deliver.

The rig-standard policies read the object's position and orientation exactly, and on the tree task a goal that
follows the tree. :class:`PoseFeed` rewrites those observation terms, history included, with measurements of the
true pose: white noise, an offset held for the episode, a measurement rate below the control rate, a delay in control
steps, lost measurements, or one measurement at the episode's start. Whole terms the rig cannot supply can be zeroed.
Every other entry of the observation passes through untouched.

A probe adds the options with :func:`add_pose_feed_args` and wraps its policy::

    feed = pose_feed_from_args(args_cli, env.unwrapped)
    if feed is not None:
        policy = feed.wrap(policy)

With every corruption at zero the feed must return the observation unchanged. ``report()`` gives the largest
difference it saw per pose (``identity_max_abs``), so a clean run checks the feed's history bookkeeping against the
environment's own.
"""

from __future__ import annotations


def add_pose_feed_args(parser) -> None:
    """Add the pose-feed options to a probe's argument parser."""
    parser.add_argument("--pose_feed", action="store_true", help="route the poses through the feed even when clean")
    parser.add_argument("--pose_noise_m", type=float, default=0.0, help="white position noise, std per axis [m]")
    parser.add_argument("--pose_noise_rad", type=float, default=0.0, help="white rotation noise, std per axis [rad]")
    parser.add_argument("--pose_bias_m", type=float, default=0.0, help="position offset held for the episode [m]")
    parser.add_argument("--pose_bias_rad", type=float, default=0.0, help="rotation offset held for the episode [rad]")
    parser.add_argument("--pose_first_only", action="store_true", help="one object measurement at the episode's start")
    parser.add_argument("--pose_rate_hz", type=float, default=0.0, help="measurement rate; 0 = every control step")
    parser.add_argument("--pose_delay_steps", type=int, default=0, help="age of a measurement in control steps")
    parser.add_argument(
        "--pose_dropout", type=float, default=0.0, help="share of measurements lost; the last one holds"
    )
    parser.add_argument(
        "--goal_from_perception",
        action="store_true",
        help="the goal term is measured too (a goal that follows a tracked body): same rate, delay and dropout",
    )
    parser.add_argument("--goal_noise_m", type=float, default=0.0)
    parser.add_argument("--goal_noise_rad", type=float, default=0.0)
    parser.add_argument("--goal_bias_m", type=float, default=0.0)
    parser.add_argument("--goal_bias_rad", type=float, default=0.0)
    parser.add_argument("--goal_first_only", action="store_true", help="one goal measurement at the episode's start")
    parser.add_argument("--obs_zero", type=str, nargs="*", default=[], help="observation terms replaced by zeros")
    parser.add_argument("--pose_seed", type=int, default=0)


def pose_feed_from_args(args, env):
    """The feed the options ask for, or None when none of them is set."""
    goal = (
        args.goal_from_perception
        or args.goal_noise_m
        or args.goal_noise_rad
        or args.goal_bias_m
        or args.goal_bias_rad
        or args.goal_first_only
    )
    corrupt = (
        args.pose_noise_m
        or args.pose_noise_rad
        or args.pose_bias_m
        or args.pose_bias_rad
        or args.pose_rate_hz
        or args.pose_delay_steps
        or args.pose_dropout
        or args.pose_first_only
        or goal
        or args.obs_zero
    )
    if not (corrupt or args.pose_feed):
        return None
    return PoseFeed(
        env,
        noise_m=args.pose_noise_m,
        noise_rad=args.pose_noise_rad,
        bias_m=args.pose_bias_m,
        bias_rad=args.pose_bias_rad,
        first_only=args.pose_first_only,
        rate_hz=args.pose_rate_hz,
        delay_steps=args.pose_delay_steps,
        dropout=args.pose_dropout,
        goal=bool(goal),
        goal_noise_m=args.goal_noise_m,
        goal_noise_rad=args.goal_noise_rad,
        goal_bias_m=args.goal_bias_m,
        goal_bias_rad=args.goal_bias_rad,
        goal_first_only=args.goal_first_only,
        zero_terms=tuple(args.obs_zero),
        seed=args.pose_seed,
    )


class _Channel:
    """One measured pose: where it sits in the observation, its corruption, and the state the corruption needs."""

    def __init__(
        self,
        name,
        pos_cols,
        quat_cols,
        n,
        device,
        torch,
        *,
        delay_steps,
        noise_m,
        noise_rad,
        bias_m,
        bias_rad,
        first_only,
    ):
        self.name = name
        self.pos_cols, self.quat_cols = pos_cols, quat_cols  # [history, 3] and [history, 4] column indices
        self.hist = pos_cols.shape[0]
        self.width = 3 if quat_cols is None else 7
        self.noise_m, self.noise_rad, self.bias_m, self.bias_rad = noise_m, noise_rad, bias_m, bias_rad
        self.first_only = first_only
        self.corrupts = bool(noise_m or noise_rad or bias_m or bias_rad or first_only)
        self.ring = torch.zeros(delay_steps + 1, n, self.width, device=device)  # true poses, newest at index 0
        self.meas = torch.zeros(n, self.width, device=device)  # the last measurement delivered
        self.fed = torch.zeros(n, self.hist, self.width, device=device)  # what the policy was shown, oldest first
        self.bias_p = torch.zeros(n, 3, device=device)
        self.bias_q = torch.zeros(n, 4, device=device)
        self.identity_max = 0.0
        self.err_p_sq = torch.zeros(3, device=device)
        self.err_p_abs = 0.0
        self.err_ang = 0.0
        self.count = 0


class PoseFeed:
    """Rewrites the pose terms of a policy observation with measurements of the true poses."""

    def __init__(
        self,
        env,
        *,
        noise_m: float = 0.0,
        noise_rad: float = 0.0,
        bias_m: float = 0.0,
        bias_rad: float = 0.0,
        first_only: bool = False,
        rate_hz: float = 0.0,
        delay_steps: int = 0,
        dropout: float = 0.0,
        goal: bool = False,
        goal_noise_m: float = 0.0,
        goal_noise_rad: float = 0.0,
        goal_bias_m: float = 0.0,
        goal_bias_rad: float = 0.0,
        goal_first_only: bool = False,
        zero_terms: tuple[str, ...] = (),
        seed: int = 0,
        group: str = "policy",
        pos_term: str = "object_position",
        quat_term: str = "object_orientation",
        goal_term: str = "target_object_position",
    ):
        import torch

        import isaaclab.utils.math as math_utils

        self._torch, self._math = torch, math_utils
        self._env, self._group = env, group
        om = env.observation_manager
        names = list(om.active_terms[group])
        dims = [int(d[0]) for d in om.group_obs_term_dim[group]]
        starts = {name: sum(dims[:i]) for i, name in enumerate(names)}
        width = dict(zip(names, dims))
        n, dev = env.num_envs, env.device
        hist = width[pos_term] // 3
        if width[pos_term] != 3 * hist or width[quat_term] != 4 * hist:
            raise ValueError(f"{pos_term} {width[pos_term]} and {quat_term} {width[quat_term]}: not one history each")

        def cols(term, per_step, first, count):
            base = starts[term] + torch.arange(hist, device=dev).unsqueeze(1) * per_step
            return base + first + torch.arange(count, device=dev).unsqueeze(0)

        self.delay_steps, self.dropout = int(delay_steps), float(dropout)
        # a measurement every `every` control steps: the nearest whole number of steps to the asked rate
        self.every = 1 if rate_hz <= 0.0 else max(1, round(1.0 / (rate_hz * float(env.step_dt))))
        self._timing = bool(self.delay_steps or self.dropout or self.every > 1)
        self._channels = [
            _Channel(
                "object",
                cols(pos_term, 3, 0, 3),
                cols(quat_term, 4, 0, 4),
                n,
                dev,
                torch,
                delay_steps=self.delay_steps,
                noise_m=noise_m,
                noise_rad=noise_rad,
                bias_m=bias_m,
                bias_rad=bias_rad,
                first_only=first_only,
            )
        ]
        if goal:
            per_step = width[goal_term] // hist
            if width[goal_term] != per_step * hist or per_step not in (3, 7):
                raise ValueError(f"{goal_term} {width[goal_term]}: not a history of positions or poses")
            self._channels.append(
                _Channel(
                    "goal",
                    cols(goal_term, per_step, 0, 3),
                    cols(goal_term, per_step, 3, 4) if per_step == 7 else None,
                    n,
                    dev,
                    torch,
                    delay_steps=self.delay_steps,
                    noise_m=goal_noise_m,
                    noise_rad=goal_noise_rad,
                    bias_m=goal_bias_m,
                    bias_rad=goal_bias_rad,
                    first_only=goal_first_only,
                )
            )
        self._zero = {term: slice(starts[term], starts[term] + width[term]) for term in zero_terms}
        self._layout = {name: [starts[name], width[name]] for name in names}
        self._gen = torch.Generator(device=dev)
        self._gen.manual_seed(int(seed))
        self._age = torch.zeros(n, dtype=torch.long, device=dev)
        self._restart = torch.ones(n, dtype=torch.bool, device=dev)
        self._last_step = None
        self._calls = 0

    def wrap(self, policy):
        """``policy`` with its observation's poses routed through the feed."""

        def fed(obs, **kwargs):
            return policy(self.apply(obs), **kwargs)

        return fed

    def restart(self) -> None:
        """Declare that the environment refilled its observation history: the feed starts over on its next call."""
        self._restart[:] = True

    def _randn(self, *shape):
        return self._torch.randn(*shape, generator=self._gen, device=self._env.device)

    def _unit(self, count):
        v = self._randn(count, 3)
        return v / self._torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp(min=1e-12)

    def _rotation(self, rotvec):
        """The quaternion of a rotation vector [rad], in the library's own convention."""
        torch = self._torch
        angle = torch.linalg.vector_norm(rotvec, dim=-1)
        axis = rotvec / angle.clamp(min=1e-12).unsqueeze(-1)
        axis = torch.where((angle > 1e-12).unsqueeze(-1), axis, torch.tensor([1.0, 0.0, 0.0], device=rotvec.device))
        return self._math.quat_from_angle_axis(angle, axis)

    def apply(self, obs):
        """The observation with the measured terms replaced by the feed's measurements."""
        torch, math_utils, env = self._torch, self._math, self._env
        tensor = obs if isinstance(obs, torch.Tensor) else obs[self._group]
        out = tensor.clone()
        n = tensor.shape[0]

        # an episode that has just begun, the first call, a skipped step and a declared restart all start over
        step_now = int(env.common_step_counter)
        fresh = (env.episode_length_buf == 0) | self._restart
        if self._last_step is None or step_now != self._last_step + 1:
            fresh = torch.ones_like(fresh)
        self._last_step = step_now
        self._restart[:] = False
        self._age[fresh] = 0
        k = int(fresh.sum())

        for ch in self._channels:
            history = tensor[:, ch.pos_cols]
            if ch.quat_cols is not None:
                history = torch.cat([history, tensor[:, ch.quat_cols]], dim=-1)
            truth = history[:, -1]
            if k:
                ch.bias_p[fresh] = ch.bias_m * self._unit(k)
                ch.bias_q[fresh] = self._rotation(ch.bias_rad * self._unit(k))

            # the true poses of the last delay_steps + 1 control steps; a new episode has no pose older than its first
            ch.ring = torch.roll(ch.ring, shifts=1, dims=0)
            ch.ring[0] = truth
            ch.ring[:, fresh] = truth[fresh].unsqueeze(0)
            source = ch.ring[self.delay_steps]

            due = (self._age % self.every) == 0
            if self.dropout > 0.0:
                due &= torch.rand(n, generator=self._gen, device=env.device) >= self.dropout
            if ch.first_only:
                due &= self._age == 0
            due |= fresh
            if ch.corrupts:
                meas = source[:, :3] + ch.bias_p + ch.noise_m * self._randn(n, 3)
                if ch.quat_cols is not None:
                    # a rotation is applied only when asked for, so an orientation nobody corrupts stays bit-exact
                    q_meas = source[:, 3:]
                    if ch.noise_rad:
                        q_meas = math_utils.quat_mul(self._rotation(ch.noise_rad * self._randn(n, 3)), q_meas)
                    if ch.bias_rad:
                        q_meas = math_utils.quat_mul(ch.bias_q, q_meas)
                    if ch.noise_rad or ch.bias_rad:
                        q_meas = math_utils.quat_unique(q_meas)
                    meas = torch.cat([meas, q_meas], dim=-1)
            else:
                meas = source
            ch.meas[due] = meas[due]

            ch.fed = torch.roll(ch.fed, shifts=-1, dims=1)
            ch.fed[:, -1] = ch.meas
            ch.fed[fresh] = ch.meas[fresh].unsqueeze(1)
            out[:, ch.pos_cols] = ch.fed[..., :3]
            diff = float((out[:, ch.pos_cols] - tensor[:, ch.pos_cols]).abs().max())
            if ch.quat_cols is not None:
                out[:, ch.quat_cols] = ch.fed[..., 3:]
                diff = max(diff, float((out[:, ch.quat_cols] - tensor[:, ch.quat_cols]).abs().max()))
            ch.identity_max = max(ch.identity_max, diff)

            err_p = ch.meas[:, :3] - truth[:, :3]
            ch.err_p_sq += (err_p**2).sum(dim=0)
            ch.err_p_abs += float(torch.linalg.vector_norm(err_p, dim=-1).sum())
            if ch.quat_cols is not None:
                ch.err_ang += float(math_utils.quat_error_magnitude(ch.meas[:, 3:], truth[:, 3:]).sum())
            ch.count += n

        for cols in self._zero.values():
            out[:, cols] = 0.0
        self._calls += 1
        self._age += 1
        if isinstance(obs, torch.Tensor):
            return out
        obs = obs.clone()
        obs[self._group] = out
        return obs

    def report(self) -> dict:
        """The feed's settings and, per pose, the error of what it delivered against the truth over every call."""
        report = {
            "measurement_every_control_steps": self.every,
            "delay_steps": self.delay_steps,
            "dropout": self.dropout,
            "zeroed_terms": sorted(self._zero),
            "calls": self._calls,
            "observation_layout_start_width": self._layout,
        }
        for ch in self._channels:
            count = max(ch.count, 1)
            report[ch.name] = {
                "noise_m": ch.noise_m,
                "noise_rad": ch.noise_rad,
                "bias_m": ch.bias_m,
                "bias_rad": ch.bias_rad,
                "first_only": ch.first_only,
                "clean": not (ch.corrupts or self._timing),
                "history_length": ch.hist,
                "identity_max_abs": ch.identity_max,
                "delivered_position_error_rms_per_axis_m": [round(float(x), 5) for x in (ch.err_p_sq / count).sqrt()],
                "delivered_position_error_mean_m": round(ch.err_p_abs / count, 5),
                "delivered_rotation_error_mean_rad": (
                    round(ch.err_ang / count, 5) if ch.quat_cols is not None else None
                ),
            }
        return report
