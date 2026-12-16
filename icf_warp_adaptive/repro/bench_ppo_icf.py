"""Train a small force-controlled cube with Newton, adaptive ICF and CENIC's patched RSL-RL.

The benchmark measures complete learning iterations on CPU. It uses the standard
tree learner settings and a small contact task, with no Isaac Sim dependency.
Run from the selected revision's icf_warp_adaptive directory.
"""

import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

import newton
import torch
import warp as wp
from rsl_rl.algorithms import PPO
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(Path.cwd()),
    str(Path.cwd() / "tests"),
    str(root / "IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/trossen_mug_lift"),
    str(root / "IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/backends"),
]
import fixtures
from bench_adaptive_contacts import make_solver
from bounded_noise import BoundedGaussianDistribution
from icf_warp import IcfParams
from ppo_performance import profile_ppo


def config():
    network = {"class_name": "MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu", "obs_normalization": True}
    return {
        "num_steps_per_env": 24,
        "save_interval": 50,
        "check_for_nan": False,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "actor": dict(
            **network,
            distribution_cfg={
                "class_name": BoundedGaussianDistribution,
                "init_std": 0.3,
                "std_type": "log",
                "std_range": (0.3, 0.3),
            },
        ),
        "critic": dict(**network),
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1.0e-4,
            "schedule": "adaptive",
            "gamma": 0.997,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
    }


class Slide:
    device = "cpu"
    num_actions = 6

    def __init__(self, n, capacity, hz):
        self.cfg = {}
        self.num_envs = n
        self.dt = 1.0 / hz
        scene = fixtures.free_cube(num_worlds=n, device="cpu", rigid_contact_max=n * capacity)
        model, self.state, self.control = scene.newton_model, scene.newton_state, scene.newton_control
        self.solver = make_solver(model, IcfParams(max_rigid_contact=capacity), self.dt)
        pipe = scene.collision_pipeline()
        self.solver.attach_collision_pipeline(pipe)
        self.contacts = pipe.contacts()
        self.q = wp.to_torch(self.state.joint_q).view(n, 7)
        self.v = wp.to_torch(self.state.joint_qd).view(n, 6)
        self.forces = wp.to_torch(self.control.joint_f).view(n, 6)
        self.q[:, 2] = 0.01998
        self.v.zero_()
        self.forces.zero_()
        self.state.clear_forces()
        self.target = self.q[:, :3].clone()
        self.target[:, 0] += torch.linspace(-0.05, 0.05, n)
        self.target[:, 2] = 0.02
        self.scale = torch.tensor([3.0, 3.0, 0.25, 0.002, 0.002, 0.002])
        self.dones = torch.zeros(n, dtype=torch.long)
        # Warm all Warp modules, including control input snapshots and collisions.
        self.simulate()
        with wp.ScopedCapture(device="cpu") as cap:
            self.simulate()
        self.graph = cap.graph
        self.env_time = 0.0
        self.reward_sum = 0.0

    def simulate(self):
        self.solver.step(self.state, self.state, self.control, self.contacts, self.dt)

    def get_observations(self):
        obs = torch.cat((self.target - self.q[:, :3], self.q[:, 3:], self.v), dim=-1)
        return TensorDict({"policy": obs}, batch_size=[self.num_envs])

    def step(self, actions):
        # Newton control lives in a persistent buffer used by every replay.
        start = time.perf_counter()
        self.forces.copy_(actions.clamp(-1, 1) * self.scale)
        wp.capture_launch(self.graph)
        obs = self.get_observations()
        reward = -1000.0 * obs["policy"][:, :3].square().sum(-1) - 0.01 * actions.square().sum(-1)
        self.reward_sum += reward.sum().item()
        self.env_time += time.perf_counter() - start
        return obs, reward, self.dones, {}


def digest(data):
    h = hashlib.sha256()

    def visit(x):
        if isinstance(x, dict):
            for key, item in x.items():
                h.update(str(key).encode())
                visit(item)
        elif isinstance(x, (list, tuple)):
            for item in x:
                visit(item)
        elif torch.is_tensor(x):
            assert torch.isfinite(x).all()
            h.update(x.detach().cpu().numpy().tobytes())
        else:
            h.update(repr(x).encode())

    visit(data)
    return h.hexdigest()


def main(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    newton.use_coord_layout_targets = True
    if "Lipschitz-constrained policy" not in inspect.getsource(PPO.update):
        raise RuntimeError("Install CENIC's RSL-RL patch first")
    env = Slide(a.worlds, a.capacity, a.hz)
    runner = OnPolicyRunner(env, config(), log_dir=a.log_dir, device="cpu")
    if hasattr(runner.alg, "_cenic_fast_ppo") and not a.standard_ppo:
        runner.alg._cenic_fast_ppo = True
        runner.logger._cenic_batch_episodes = True
    if a.no_share:
        runner.alg._cenic_share_actor = False
    output = runner.alg.actor.mlp[-1]
    with torch.no_grad():
        output.weight.zero_()
        output.bias.zero_()
    samples = []
    times = {}
    base_step = runner.alg.optimizer.step

    def opt_step(*args, **kwargs):
        times["steps"] += 1
        return base_step(*args, **kwargs)

    runner.alg.optimizer.step = opt_step
    act, ret, update, log = runner.alg.act, runner.alg.compute_returns, runner.alg.update, runner.logger.log

    def start_step(*args, **kwargs):
        if not times:
            times.update(start=time.perf_counter(), steps=0)
            env.env_time = 0.0
        return act(*args, **kwargs)

    def returns(*args, **kwargs):
        times["returns"] = time.perf_counter()
        return ret(*args, **kwargs)

    def learn(*args, **kwargs):
        times["update"] = time.perf_counter()
        # Limit the thread experiment to PPO. Leave simulation, inference,
        # advantage reductions and RNG seeding on the original thread count.
        try:
            if a.update_threads != 1:
                torch.set_num_threads(a.update_threads)
            return update(*args, **kwargs)
        finally:
            if a.update_threads != 1:
                torch.set_num_threads(1)
            times["update_end"] = time.perf_counter()

    def finish(**kwargs):
        log(**kwargs)
        end = time.perf_counter()
        assert times["steps"] == 20
        samples.append(
            {
                "iteration": kwargs["it"],
                "steps": times["steps"],
                "env_ms": env.env_time * 1000,
                "rollout_ms": (times["returns"] - times["start"]) * 1000,
                "gae_ms": (times["update"] - times["returns"]) * 1000,
                "update_ms": (times["update_end"] - times["update"]) * 1000,
                "total_ms": (end - times["start"]) * 1000,
                "lr": kwargs["learning_rate"],
                "loss": kwargs["loss_dict"],
                "reward_sum": env.reward_sum,
            }
        )
        times.clear()

    runner.alg.act = start_step
    runner.alg.compute_returns = returns
    runner.alg.update = learn
    runner.logger.log = finish
    if a.log_dir:
        os.environ["CENIC_PPO_WARMUP"] = str(a.warmup)
        with profile_ppo(runner, "force-controlled-cube", str(Path(a.log_dir) / "profile.json")):
            runner.learn(a.warmup + a.iterations)
        runner.logger.writer.close()
    else:
        runner.learn(a.warmup + a.iterations)
    stats = env.solver.status_summary()
    assert stats["boundaries"] == 1 + 24 * (a.warmup + a.iterations)
    assert stats["solve_failures"] == stats["diverged_worlds"] == 0, stats
    assert len(samples) == a.warmup + a.iterations
    results = dict(
        **vars(a),
        samples=samples,
        fast_ppo=getattr(runner.alg, "_cenic_fast_ppo", False),
        shared_actor=getattr(runner.alg, "_cenic_used_shared_actor", False),
        status=stats,
        learner_sha256=digest(runner.alg.save()),
        simulation_sha256=digest(
            [
                env.q,
                env.v,
                wp.to_torch(env.solver._ideal_dt),
                wp.to_torch(env.solver.accepted_count),
                wp.to_torch(env.solver.rejected_count),
            ]
        ),
        rng_sha256=digest(torch.get_rng_state()),
        contacts=int(env.solver.contact_patches.env_pair_total_wp.numpy().sum()),
        measured_transitions=a.iterations * 24 * a.worlds,
    )
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds", type=int, default=256)
    p.add_argument("--capacity", type=int, default=1024)
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hz", type=int, default=450)
    p.add_argument("--standard-ppo", action="store_true", help="Disable the optional CENIC PPO optimizations")
    p.add_argument("--log-dir", help="Enable TensorBoard, checkpoints and wall-clock profile.json")
    p.add_argument("--update-threads", type=int, default=1, help="Intra-op workers only during PPO.update")
    p.add_argument("--no-share", action="store_true", help="Keep the previous two-forward PPO path for comparison")
    args = p.parse_args()
    if min(args.worlds, args.hz, args.iterations, args.capacity, args.update_threads) <= 0 or args.warmup < 0:
        p.error("Sizes and rates must be positive, and warmup must be nonnegative.")
    main(args)
