# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Checks of the success-paced stage curriculum (standard_rewards.success_paced_stages) and of the reward weight
read from a stage (standard_rewards.reward_weight_from_attr), on a stand-in env: the stages fill one after the other
while every episode succeeds, one step per window; they empty in the reverse order while every episode fails; they
hold in between; a window with too few episodes moves nothing; and a weight is its end value times its stage.

    python scripts/probes/test_success_paced_stages.py
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import torch

from isaaclab_tasks.contrib.trossen_mug_lift.standard_rewards import reward_weight_from_attr, success_paced_stages

ATTRS = ("_a", "_b", "_c")
WINDOW = 480


def run(success_at, windows: int, episodes: int = 512, start=None):
    """Stages after each window of ``WINDOW`` env steps, the share ``success_at(window)`` of the ``episodes`` finished
    in it being successes. ``start`` continues from an earlier run's term and env."""
    if start is None:
        hung = SimpleNamespace(func=SimpleNamespace(_succeeded=torch.zeros(episodes, dtype=torch.bool)))
        penalty = SimpleNamespace(weight=0.0)
        env = SimpleNamespace(
            common_step_counter=0,
            reward_manager=SimpleNamespace(get_term_cfg=lambda name: {"hung": hung, "penalty": penalty}[name]),
        )
        term = object.__new__(success_paced_stages)
        term._attrs, term._progress, term._succ, term._count, term._last_update = ATTRS, 0.0, 0.0, 0.0, 0
        term._write(env)
        first = 0
    else:
        term, env, hung, penalty, first = start
    rows = []
    for w in range(first, first + windows):
        env.common_step_counter = (w + 1) * WINDOW
        hung.func._succeeded[:] = False
        hung.func._succeeded[: int(round(success_at(w) * episodes))] = True
        term(env, torch.arange(episodes), attrs=ATTRS, success_source="reward:hung", min_episodes=256)
        reward_weight_from_attr(env, None, "penalty", "_a", -40.0)
        rows.append((tuple(getattr(env, a) for a in ATTRS), penalty.weight))
    return rows, (term, env, hung, penalty, first + windows)


def close(a, b) -> bool:
    return all(abs(x - y) < 1e-9 for x, y in zip(a, b))


def main() -> int:
    checks = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # every episode succeeds: 0.05 per window, 20 windows per stage
    up, state = run(lambda w: 1.0, 70)
    got = [up[i][0] for i in (0, 9, 19, 20, 29, 39, 49, 59, 69)]
    want = [
        (0.05, 0, 0),
        (0.5, 0, 0),
        (1, 0, 0),
        (1, 0.05, 0),
        (1, 0.5, 0),
        (1, 1, 0),
        (1, 1, 0.5),
        (1, 1, 1),
        (1, 1, 1),
    ]
    check(
        "stages fill one after the other, one step per window",
        all(close(a, b) for a, b in zip(got, want)),
        f"{got[3]}, {got[6]}",
    )
    check(
        "a later stage is above zero only with every earlier one at one",
        all(s[i] == 1.0 for s, _ in up for i in range(2) if s[i + 1] > 0.0),
        "70 windows",
    )
    check(
        "the weight is its end value times its stage",
        close([w for _, w in up], [-40.0 * s[0] for s, _ in up]) and abs(up[9][1] + 20.0) < 1e-9,
        f"{up[9][1]}",
    )
    # every episode fails: the last stage empties first
    down, state = run(lambda w: 0.0, 30, start=state)
    got = [down[i][0] for i in (0, 9, 19, 20, 29)]
    want = [(1, 1, 0.95), (1, 1, 0.5), (1, 1, 0), (1, 0.95, 0), (1, 0.5, 0)]
    check("stages empty in the reverse order", all(close(a, b) for a, b in zip(got, want)), f"{got[0]}, {got[3]}")
    # success between the thresholds: nothing moves
    hold, state = run(lambda w: 0.45, 10, start=state)
    check("between the thresholds the stages hold", all(close(s, (1, 0.5, 0)) for s, _ in hold), f"{hold[-1][0]}")
    # too few episodes in a window: nothing moves, however they end
    few, _ = run(lambda w: 1.0, 1, episodes=100)
    check("a window with too few episodes moves nothing", close(few[0][0], (0, 0, 0)), f"{few[0][0]}")
    print(f"{sum(checks)}/{len(checks)} checks pass")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
