"""CENIC feedforward PPO settings and optional full training timings."""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


def configure_ppo(runner, task: str) -> None:
    """Use the pinned RSL-RL performance patch on the rig tasks only by default."""
    rig = task in {
        "IsaacContrib-MugHang-Trossen-Std-v0",
        "IsaacContrib-MugHang-Trossen-Outcome-v0",
        "IsaacContrib-BoardPick-Trossen-v0",
    }
    enabled = os.environ.get("CENIC_FAST_PPO", "1" if rig else "0") == "1"
    if not enabled:
        return
    if not hasattr(runner.alg, "_cenic_fast_ppo") or not hasattr(runner.logger, "_flush_cenic_episodes"):
        msg = "CENIC PPO performance patch missing. Run bash install/apply_ppo_perf.sh from the repository root."
        if os.environ.get("CENIC_FAST_PPO") == "1":
            raise RuntimeError(msg)
        warnings.warn(msg, stacklevel=2)
        return
    share = os.environ.get("CENIC_PPO_SHARE", "1") == "1"
    if share and not hasattr(runner.alg, "_cenic_share_actor"):
        warnings.warn("Run bash install/apply_ppo_perf.sh to enable actor reuse.", stacklevel=2)
    runner.alg._cenic_share_actor = share
    runner.alg._cenic_fast_ppo = True
    runner.logger._cenic_batch_episodes = True


@contextmanager
def profile_ppo(runner, task: str, path: str):
    """Measure the real runner, synchronizing only at the two ends of the window.

    Wall time includes logging, any video and checkpoint writes, and the final
    save. Stream intervals are diagnostics. They exclude logging and saving.
    """
    import torch

    if runner.is_distributed:
        raise ValueError("Use one process for CENIC_PPO_PROFILE.")
    warmup = int(os.environ.get("CENIC_PPO_WARMUP", "3"))
    if warmup < 0:
        raise ValueError("CENIC_PPO_WARMUP must be nonnegative.")
    expected = os.environ.get("ICF_WARP_PATH")
    if expected:
        source = getattr(sys.modules.get("icf_warp"), "__file__", None)
        if not source or Path(source).resolve().parent != (Path(expected) / "icf_warp").resolve():
            raise RuntimeError(f"ICF_WARP_PATH specified {expected}, but the runner loaded {source}.")
    device = torch.device(runner.device)
    cuda = device.type == "cuda"
    phases = []
    active = []
    iteration = 0
    start = None

    def stamp():
        if not cuda:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(device))
        return event

    def milliseconds(a, b):
        return a.elapsed_time(b) if cuda else (b - a) * 1000

    alg = runner.alg
    act, returns, update = alg.act, alg.compute_returns, alg.update

    def begin(*args, **kwargs):
        nonlocal start
        if iteration >= warmup and not active:
            if start is None:
                if cuda:
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
            active.append(stamp())
        return act(*args, **kwargs)

    def gae(*args, **kwargs):
        if active:
            active.append(stamp())
        return returns(*args, **kwargs)

    def optimize(*args, **kwargs):
        nonlocal iteration
        if active:
            active.append(stamp())
        loss = update(*args, **kwargs)
        if active:
            phases.append((*active, stamp()))
            active.clear()
        iteration += 1
        return loss

    with (
        patch.object(alg, "act", begin),
        patch.object(alg, "compute_returns", gae),
        patch.object(alg, "update", optimize),
    ):
        yield
        if cuda:
            torch.cuda.synchronize(device)
        end = time.perf_counter()
    if start is None or not phases:
        raise ValueError("CENIC_PPO_WARMUP must be smaller than the number of learning iterations.")
    n = runner.env.num_envs
    steps = runner.cfg["num_steps_per_env"]
    transitions = n * steps * len(phases)
    samples = [
        {"rollout_ms": milliseconds(a, b), "gae_ms": milliseconds(b, c), "update_ms": milliseconds(c, d)}
        for a, b, c, d in phases
    ]
    report = {
        "task": task,
        "device": str(device),
        "worlds": n,
        "steps_per_env": steps,
        "warmup": warmup,
        "iterations": len(phases),
        "transitions": transitions,
        "wall_s": end - start,
        "transitions_per_s": transitions / (end - start),
        "fast_ppo": getattr(alg, "_cenic_fast_ppo", False),
        "shared_actor": getattr(alg, "_cenic_used_shared_actor", False),
        "samples": samples,
    }
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[CENIC] {report['transitions_per_s']:.1f} transitions/s including PPO and output writes ({dest})")
