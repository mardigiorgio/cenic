# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Known-truth checks of the bounded action noise (trossen_mug_lift/bounded_noise.py), without a simulator.

A Gaussian policy head whose mean is fixed at zero is fitted by gradient ascent on the likelihood of data whose spread
is known, so the std the fit must move to is known without computing it from the module under test:

The fit runs in the learner's call pattern (a no-gradient build, then optimizer steps that each build the distribution
twice before one backward pass), which an in-place projection inside the gradient pass does not survive.

1. data narrower than the ceiling, parameter started ABOVE the ceiling (where a checkpoint of the stock module leaves
   it): the bounded std must come down to the data's spread; the stock module must stay at the ceiling (the defect).
2. data wider than the ceiling: the bounded std must end at the ceiling, and then follow narrow data down again.
3. data narrower than the floor: the bounded std must end at the floor, and then follow wide data up again.
4. started exactly at the ceiling (a fresh run) with a few steps of wide data first: same as 2.

    python scripts/probes/test_bounded_noise.py
"""

import importlib.util
import math
import os
import sys

import torch
from rsl_rl.modules.distribution import GaussianDistribution

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location(
    "bounded_noise",
    os.path.join(_HERE, "../../source/isaaclab_tasks/isaaclab_tasks/contrib/trossen_mug_lift/bounded_noise.py"),
)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
BoundedGaussianDistribution = _MOD.BoundedGaussianDistribution

FLOOR, CEILING, DIM = 0.05, 0.3, 4


def fit(dist, spread: float, steps: int, seed: int) -> list[float]:
    """Maximize the likelihood of zero-mean data of the given spread, in the learner's call pattern: the distribution
    is built without gradients (the rollout), then several optimizer steps follow, each building it twice with
    gradients before one backward pass (the update). Returns the std the module ends with."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(dist.parameters(), lr=1e-2)
    for _ in range(steps // 4):
        with torch.inference_mode():
            dist.update(torch.zeros(16, DIM))
            dist.sample()
        for _ in range(4):
            data = spread * torch.randn(4096, DIM, generator=gen)
            dist.update(torch.zeros(4096, DIM))
            loss = -dist.log_prob(data).mean()
            dist.update(torch.zeros(4096, DIM))
            loss = loss - 0.0 * dist.log_prob(data).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.inference_mode():
        dist.update(torch.zeros(1, DIM))
        return [float(s) for s in dist.std[0]]


def make(cls, start: float):
    dist = cls(DIM, init_std=CEILING, std_range=(FLOOR, CEILING), std_type="log")
    with torch.no_grad():
        dist.log_std_param.fill_(math.log(start))
    return dist


def main() -> int:
    checks = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # 1. narrow data, parameter above the ceiling
    bounded = fit(make(BoundedGaussianDistribution, 0.305), 0.12, 600, 0)
    stock = fit(make(GaussianDistribution, 0.305), 0.12, 600, 0)
    check(
        "bounded std follows narrow data down from above the ceiling",
        all(abs(s - 0.12) < 0.01 for s in bounded),
        f"{bounded}",
    )
    check(
        "stock std stays at the ceiling (the defect this module removes)",
        all(abs(s - CEILING) < 1e-6 for s in stock),
        f"{stock}",
    )
    # 2. wide data: the ceiling holds, and the std is not stuck there
    dist = make(BoundedGaussianDistribution, 0.2)
    up = fit(dist, 0.8, 600, 1)
    check("bounded std stops at the ceiling under wide data", all(abs(s - CEILING) < 1e-6 for s in up), f"{up}")
    down = fit(dist, 0.12, 900, 2)
    check("and comes back down under narrow data", all(abs(s - 0.12) < 0.01 for s in down), f"{down}")
    # 3. data narrower than the floor: the floor holds, and the std is not stuck there
    dist = make(BoundedGaussianDistribution, 0.2)
    low = fit(dist, 0.01, 900, 3)
    check("bounded std stops at the floor under very narrow data", all(abs(s - FLOOR) < 1e-6 for s in low), f"{low}")
    back = fit(dist, 0.2, 900, 4)
    check("and comes back up under wider data", all(abs(s - 0.2) < 0.015 for s in back), f"{back}")
    # 4. a fresh run: started exactly at the ceiling, pushed up first
    dist = make(BoundedGaussianDistribution, CEILING)
    fit(dist, 0.8, 20, 5)
    fresh = fit(dist, 0.12, 900, 6)
    check(
        "a std started at the ceiling and pushed up first still follows narrow data",
        all(abs(s - 0.12) < 0.01 for s in fresh),
        f"{fresh}",
    )
    stock = make(GaussianDistribution, CEILING)
    fit(stock, 0.8, 20, 5)
    stuck = fit(stock, 0.12, 900, 6)
    check(
        "the stock module in the same sequence stays at the ceiling",
        all(abs(s - CEILING) < 1e-6 for s in stuck),
        f"{stuck}",
    )
    # 5. the parameter itself stays inside the range (no run-away past a bound while the gradient points outward)
    dist = make(BoundedGaussianDistribution, 0.2)
    fit(dist, 0.8, 2000, 7)
    param = [float(v) for v in dist.log_std_param.detach()]
    check(
        "the parameter ends on the ceiling, not past it",
        all(abs(v - math.log(CEILING)) < 1e-6 for v in param),
        f"{param}",
    )
    # 6. the ceiling schedule: knots, the line between them, the constants outside; and the std follows a lowered ceiling
    spec = importlib.util.spec_from_file_location(
        "rl_utils", os.path.join(_HERE, "../../source/isaaclab_rl/isaaclab_rl/rsl_rl/utils.py")
    )
    rl_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rl_utils)
    sched = "0.1@300,0.3@100"  # knots given out of order
    got = [rl_utils.std_ceiling_at(sched, it) for it in (0, 100, 150, 200, 300, 900)]
    want = [0.3, 0.3, 0.25, 0.2, 0.1, 0.1]
    check(
        "ceiling schedule: constant, linear between the knots, constant",
        all(abs(a - b) < 1e-12 for a, b in zip(got, want)),
        f"{got}",
    )
    steps = [rl_utils.std_ceiling_at(sched, it) for it in range(100, 301)]
    check(
        "ceiling schedule falls by the same amount every iteration between the knots",
        max(abs((a - b) - 0.001) for a, b in zip(steps[:-1], steps[1:])) < 1e-12,
        "200 steps of 0.001",
    )
    dist = make(BoundedGaussianDistribution, CEILING)
    dist.std_range[1] = 0.1
    dist.log_std_range[1] = math.log(0.1)
    lowered = fit(dist, 0.8, 40, 8)
    check("a lowered ceiling holds under wide data", all(abs(s - 0.1) < 1e-6 for s in lowered), f"{lowered}")
    # 7. floor and ceiling together: the ceiling never under the floor; one schedule for both pins the std
    pin = "0.3@100,0.05@200,0.03@300"
    got = [rl_utils.std_bounds_at(it, 0.3, pin, pin) for it in (0, 100, 150, 200, 250, 300, 900)]
    want = [0.3, 0.3, 0.175, 0.05, 0.04, 0.03, 0.03]
    check(
        "one schedule for floor and ceiling: both on the schedule",
        all(abs(lo - w) < 1e-12 and abs(hi - w) < 1e-12 for (lo, hi), w in zip(got, want)),
        f"{got}",
    )
    got = [rl_utils.std_bounds_at(it, 0.1, pin) for it in (0, 150, 200, 300)]
    want = [(0.1, 0.3), (0.1, 0.175), (0.1, 0.1), (0.1, 0.1)]
    check(
        "no floor schedule: the floor stays and the ceiling stops on it",
        all(abs(a - c) < 1e-12 and abs(b - d) < 1e-12 for (a, b), (c, d) in zip(got, want)),
        f"{got}",
    )
    for spread, seed in ((0.8, 9), (0.01, 10)):
        dist = make(BoundedGaussianDistribution, CEILING)
        dist.std_range[0], dist.std_range[1] = 0.1, 0.1
        dist.log_std_range[0], dist.log_std_range[1] = math.log(0.1), math.log(0.1)
        pinned = fit(dist, spread, 40, seed)
        check(
            f"a pinned std holds under data of spread {spread}", all(abs(v - 0.1) < 1e-6 for v in pinned), f"{pinned}"
        )
    # 8. the std for a curriculum stage: the ends, the middle, and a stage outside [0, 1]
    got = [rl_utils.std_from_stage(v, 0.3, 0.1) for v in (-1.0, 0.0, 0.25, 0.5, 1.0, 2.0)]
    want = [0.3, 0.3, 0.25, 0.2, 0.1, 0.1]
    check(
        "std for a stage: linear between its ends, held outside",
        all(abs(a - b) < 1e-12 for a, b in zip(got, want)),
        f"{got}",
    )
    # 9. the first rows act on the mean in the rollout, and only there
    dist = make(BoundedGaussianDistribution, CEILING)
    mean = torch.randn(16, DIM, generator=torch.Generator().manual_seed(11))
    BoundedGaussianDistribution.mean_rows = 2
    try:
        with torch.inference_mode():
            dist.update(mean)
            drawn = dist.sample()
        check(
            "mean rows: the first rows are the mean, every other row is not",
            bool((drawn[:2] == mean[:2]).all()) and bool((drawn[2:] != mean[2:]).any(dim=1).all()),
            f"largest gap in the mean rows {float((drawn[:2] - mean[:2]).abs().max())}",
        )
        dist.update(mean)
        drawn = dist.sample()
        check("mean rows: nothing is replaced outside the rollout", bool((drawn != mean).any(dim=1).all()), "grad on")
    finally:
        BoundedGaussianDistribution.mean_rows = 0
    with torch.inference_mode():
        dist.update(mean)
        drawn = dist.sample()
    check("mean rows off: every row is sampled", bool((drawn != mean).any(dim=1).all()), "default")
    print(f"{sum(checks)}/{len(checks)} checks pass")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
