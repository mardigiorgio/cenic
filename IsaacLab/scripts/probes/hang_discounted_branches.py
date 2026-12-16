# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Discounted return-to-go from the arrival at the branch, split by what the world did next.

Input: a probe_hang_policy.py --series_out file. Arrival = first step the mug is clamped within ARRIVE_M of the
pre-insertion pose. From there the step rewards are summed with discount gamma up to the world's end; a world
still running at the end of the record gets the steady tail (mean of its last TAIL steps over 1 - gamma), which is
what a critic bootstraps at a time-out.
"""

import sys

import numpy as np

ARRIVE_M, TAIL = 0.05, 15


def returns(rew, alive, t0, gamma):
    """rew, alive: [T, n]; t0: [n] arrival step (-1 = none). Discounted sum from t0 with the steady tail."""
    T, n = rew.shape
    out = np.full(n, np.nan)
    for i in range(n):
        if t0[i] < 0:
            continue
        live = np.nonzero(alive[t0[i] :, i] > 0.5)[0]
        if live.size == 0:
            continue
        end = t0[i] + live[-1] + 1  # one past the last live step
        r = rew[t0[i] : end, i]
        g = float((r * gamma ** np.arange(r.size)).sum())
        if end == T and gamma < 1.0:  # ran to the end of the record: bootstrap the steady state
            g += gamma**r.size * float(r[-TAIL:].mean()) / (1.0 - gamma)
        out[i] = g
    return out


def selftest():
    T, n, c = 200, 3, 0.7
    rew = np.full((T, n), c)
    alive = np.ones((T, n))
    alive[120:, 2] = 0.0  # world 2 ends at step 120
    t0 = np.array([0, 50, 100])
    for gamma in (0.9, 0.99, 0.997):
        g = returns(rew, alive, t0, gamma)
        # a constant reward that never ends is worth c / (1 - gamma) from any step
        assert abs(g[0] - c / (1 - gamma)) < 1e-6 and abs(g[1] - c / (1 - gamma)) < 1e-6, (gamma, g)
        # a world that ends after 20 steps holds the finite geometric sum
        assert abs(g[2] - c * (1 - gamma**20) / (1 - gamma)) < 1e-9, (gamma, g)
    g1 = returns(rew, alive, t0, 1.0)
    assert abs(g1[0] - c * T) < 1e-9 and abs(g1[2] - c * 20) < 1e-9
    # later reward is worth less: a pulse at step k is worth gamma**k
    rew2 = np.zeros((T, 1))
    rew2[30, 0] = 5.0
    assert abs(returns(rew2, np.ones((T, 1)), np.array([0]), 0.95)[0] - 5.0 * 0.95**30) < 1e-9
    print("selftest: PASS")


def main(path):
    z = np.load(path, allow_pickle=True)
    s, f = z["series"], [str(x) for x in z["fields"]]
    ch = {name: s[:, k, :] for k, name in enumerate(f)}
    T, n = ch["reward"].shape
    alive, held, thr = ch["alive"] > 0.5, ch["held"] > 0.5, ch["threaded"] > 0.5
    near = alive & held & (ch["pre_insert"] < ARRIVE_M)
    t0 = np.where(near.any(axis=0), near.argmax(axis=0), -1)
    after = np.arange(T)[:, None] >= t0[None, :]
    threaded_after = (thr & alive & after).any(axis=0)
    toppled = (ch["tree_toppled"] > 0.5).any(axis=0)
    last_live = np.where(alive.any(axis=0), T - 1 - alive[::-1].argmax(axis=0), 0)
    hung = ch["reward_hung"][last_live, np.arange(n)] > 0.0
    arrived = t0 >= 0
    attempt = arrived & (threaded_after | toppled)
    park = arrived & ~attempt
    groups = {
        "attempted (threaded or toppled)": attempt,
        "  of those: hung at the end": attempt & hung,
        "  of those: toppled the tree": attempt & toppled,
        "  of those: neither": attempt & ~hung & ~toppled,
        "stayed out (never threaded)": park,
    }
    print(
        f"{path.split('/')[-1]}: {n} worlds, {int(arrived.sum())} arrived, arrival step median {int(np.median(t0[arrived]))}"
    )
    und = ch["reward"] * alive
    print(
        f"  whole-episode reward, plain sum: hung {und[:, hung].sum(axis=0).mean():.1f}, not hung {und[:, ~hung].sum(axis=0).mean():.1f}"
    )
    gammas = (0.99, 0.995, 0.997, 0.999, 1.0)
    print("  " + " " * 34 + "worlds " + " ".join(f"g={g:<6}" for g in gammas))
    for name, m in groups.items():
        row = [
            np.nanmean(returns(ch["reward"], alive.astype(float), np.where(m, t0, -1), g)) if m.any() else float("nan")
            for g in gammas
        ]
        print(f"  {name:<34}{int(m.sum()):>6} " + " ".join(f"{v:8.1f}" for v in row))


if __name__ == "__main__":
    selftest()
    for p in sys.argv[1:]:
        main(p)
