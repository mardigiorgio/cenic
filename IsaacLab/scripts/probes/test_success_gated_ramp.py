# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Checks of the success-gated penalty ramp (standard_rewards.success_gated_reward_weight) on a stand-in env: the
ramp starts at the first step where the success rate has reached its threshold AND ``not_before_step`` env steps
have run, runs linearly over ``ramp_steps`` from that step, and stays started when success falls again. With
``stages`` the weight goes through each stage's weight in turn: never past a stage before that stage's step, never
into a stage while the one before it is still ramping or while success is under the threshold, and one stage given
as ``stages`` is the plain ramp.

    python scripts/probes/test_success_gated_ramp.py
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import torch

from isaaclab_tasks.contrib.trossen_mug_lift.standard_rewards import success_gated_reward_weight

N = 6400  # finished episodes per call: enough for the running rate to equal the batch's at once


def weights(success_at, not_before_step: int, steps: range, stages=None) -> dict[int, float]:
    """The penalty's weight at each env step in ``steps``, with every finished episode a success from the steps in
    ``success_at`` on and a failure elsewhere."""
    penalty = SimpleNamespace(weight=0.0)
    hung = SimpleNamespace(func=SimpleNamespace(_succeeded=torch.zeros(N, dtype=torch.bool)))
    env = SimpleNamespace(
        common_step_counter=0,
        reward_manager=SimpleNamespace(get_term_cfg=lambda name: {"penalty": penalty, "hung": hung}[name]),
    )
    term = object.__new__(success_gated_reward_weight)
    term._rate, term._start_step, term._stage = 0.0, None, -1
    out = {}
    for step in steps:
        env.common_step_counter = step
        hung.func._succeeded[:] = success_at(step)
        term(
            env,
            torch.arange(N),
            term_name="penalty",
            start_weight=0.0,
            end_weight=-40.0,
            success_threshold=0.25,
            ramp_steps=100,
            success_source="reward:hung",
            not_before_step=not_before_step,
            stages=stages,
        )
        out[step] = penalty.weight
    return out


def main() -> int:
    checks = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    steps = range(0, 1400, 10)
    # success from the first step, the gate at step 1000
    w = weights(lambda step: True, 1000, steps)
    check(
        "nothing before the gate, however early the success", all(w[s] == 0.0 for s in steps if s < 1000), f"{w[990]}"
    )
    got = [w[1000], w[1050], w[1100], w[1390]]
    check(
        "the ramp runs from the gate", all(abs(a - b) < 1e-9 for a, b in zip(got, [0.0, -20.0, -40.0, -40.0])), f"{got}"
    )
    # no gate: the ramp runs from the first success
    w = weights(lambda step: step >= 200, 0, steps)
    got = [w[190], w[200], w[250], w[300]]
    check(
        "without a gate the ramp runs from the success",
        all(abs(a - b) < 1e-9 for a, b in zip(got, [0.0, 0.0, -20.0, -40.0])),
        f"{got}",
    )
    # success only after the gate: the ramp waits for it
    w = weights(lambda step: step >= 1200, 1000, steps)
    got = [w[1000], w[1190], w[1200], w[1250], w[1300]]
    check(
        "past the gate the ramp still waits for the success",
        all(abs(a - b) < 1e-9 for a, b in zip(got, [0.0, 0.0, 0.0, -20.0, -40.0])),
        f"{got}",
    )
    # success, then none: the started ramp completes
    w = weights(lambda step: 1000 <= step < 1020, 1000, steps)
    got = [w[1050], w[1100], w[1390]]
    check(
        "a started ramp completes when success falls",
        all(abs(a - b) < 1e-9 for a, b in zip(got, [-20.0, -40.0, -40.0])),
        f"{got}",
    )
    # stages: -10 from step 300, -40 from step 600, each over 100 steps
    two = ((300, -10.0), (600, -40.0))
    long = range(0, 1000, 10)
    w = weights(lambda step: True, 0, long, stages=two)
    got = [w[290], w[300], w[350], w[400], w[590], w[600], w[650], w[700], w[990]]
    check(
        "two stages run in turn from their steps",
        all(abs(a - b) < 1e-9 for a, b in zip(got, [0.0, 0.0, -5.0, -10.0, -10.0, -10.0, -25.0, -40.0, -40.0])),
        f"{got}",
    )
    check(
        "the weight never rises along the stages",
        all(w[b] <= w[a] + 1e-12 for a, b in zip(list(long)[:-1], list(long)[1:])),
        f"{min(w.values())}..{max(w.values())}",
    )
    # the first stage is late (success only from step 560): the second waits for its ramp to end
    w = weights(lambda step: step >= 560, 0, long, stages=two)
    got = [w[550], w[560], w[610], w[650], w[660], w[710], w[760]]
    check(
        "a stage waits for the ramp before it",
        all(abs(a - b) < 1e-9 for a, b in zip(got, [0.0, 0.0, -5.0, -9.0, -10.0, -25.0, -40.0])),
        f"{got}",
    )
    # success stops between the stages: the second does not start until it is back
    w = weights(lambda step: step < 420 or step >= 800, 0, long, stages=two)
    got = [w[400], w[600], w[790], w[800], w[850], w[900]]
    check(
        "a stage waits for the success",
        all(abs(a - b) < 1e-9 for a, b in zip(got, [-10.0, -10.0, -10.0, -10.0, -25.0, -40.0])),
        f"{got}",
    )
    # one stage is the plain ramp
    plain = weights(lambda step: step >= 200, 300, long)
    one = weights(lambda step: step >= 200, 0, long, stages=((300, -40.0),))
    check(
        "one stage is the plain gated ramp",
        all(abs(plain[s] - one[s]) < 1e-12 for s in long) and abs(plain[350] + 20.0) < 1e-9,
        f"largest difference {max(abs(plain[s] - one[s]) for s in long)}",
    )
    print(f"{sum(checks)}/{len(checks)} checks pass")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
