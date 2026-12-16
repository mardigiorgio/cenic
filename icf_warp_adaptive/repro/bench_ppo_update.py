"""Replay one Newton rollout through both PPO updates on CPU or CUDA.

Run from icf_warp_adaptive with the CENIC performance patches installed.
The cube runs on CPU. The selected device executes the entire PPO update.
Only updates are timed. Use bench_icf_ppo.sh to time the real rig end to end.
"""

import argparse
import copy
import json
import time
from statistics import mean

import newton
import torch
import warp as wp
from bench_ppo_icf import OnPolicyRunner, Slide, config, digest


def replay(alg, update, args):
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    saved = copy.deepcopy(alg.save())
    lr, cursor = alg.learning_rate, alg.storage.step
    cpu_rng = torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(device) if cuda else None
    timings = {"before": [], "after": []}
    reference = None
    for i in range(args.repeats + 1):
        # One untimed pair, then alternate order. RSL-RL 5.4.1 clear()
        # resets only the write cursor. Both updates read the same storage.
        for share in (True, False) if i % 2 == 0 else (False, True):
            alg._cenic_share_actor = share
            snapshot = copy.deepcopy(saved)
            # RSL updates its observation statistics in inference mode.
            with torch.inference_mode():
                alg.load(snapshot, None, True)
            alg.learning_rate, alg.storage.step = lr, cursor
            torch.set_rng_state(cpu_rng)
            if cuda:
                torch.cuda.set_rng_state(gpu_rng, device)
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            loss = update()
            if cuda:
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            if alg._cenic_used_shared_actor != share:
                raise RuntimeError("The shared actor path did not activate. Check model and installation.")
            signature = {
                "learner": digest(alg.save()),
                "rng": digest([torch.get_rng_state(), torch.cuda.get_rng_state(device) if cuda else None]),
                "losses": loss,
                "lr": alg.learning_rate,
            }
            if reference is None:
                reference = signature
            for key, value in signature.items():
                if reference[key] != value:
                    raise AssertionError(f"Mismatch in {key} on pair {i} with sharing={share}")
            if i:
                timings["after" if share else "before"].append(elapsed)

    speedup = mean(timings["before"]) / mean(timings["after"])
    print(json.dumps({**vars(args), "seconds": timings, "speedup": speedup, **reference}, allow_nan=False))
    return loss


def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    newton.use_coord_layout_targets = True
    runner = OnPolicyRunner(Slide(args.worlds, 1024, 450), config(), device=args.device)
    alg = runner.alg
    if not hasattr(alg, "_cenic_share_actor"):
        raise RuntimeError("Run bash install/apply_ppo_perf.sh from the repository root first.")
    alg._cenic_fast_ppo = True
    alg._cenic_share_actor = False
    with torch.no_grad():
        alg.actor.mlp[-1].weight.zero_()
        alg.actor.mlp[-1].bias.zero_()
    update = alg.update

    def measure():
        if not alg.optimizer.state:
            return update()  # Warm up Adam and collect the next rollout with an updated policy.
        torch.set_num_threads(args.threads)
        try:
            return replay(alg, update, args)
        finally:
            torch.set_num_threads(1)

    alg.update = measure
    runner.learn(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--device", default="cpu", help="PPO device, e.g. cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    options = parser.parse_args()
    if min(options.worlds, options.repeats, options.threads) <= 0:
        parser.error("Worlds, repeats and threads must be positive.")
    main(options)
