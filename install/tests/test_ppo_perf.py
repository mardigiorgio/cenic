"""Parity tests for an installed CENIC RSL-RL 5.4.1 with the performance patch."""

import copy
import json
import os
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils.logger import Logger
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/backends"))
from ppo_performance import configure_ppo, profile_ppo

sys.path.insert(0, str(ROOT / "IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/trossen_mug_lift"))
from bounded_noise import BoundedGaussianDistribution

DEVICE = os.environ.get("CENIC_TEST_DEVICE", "cpu")


class Recorder:
    def __init__(self):
        self.entries = []

    def add_scalar(self, key, value, step):
        self.entries.append((key, float(value), step))


def make_logger(*, rnd=False, writer=True):
    cfg = {"algorithm": {"rnd_cfg": {"weight": 0.1} if rnd else None}, "num_steps_per_env": 8}
    logger = Logger(None, cfg, {}, 37, False, 1, 0, DEVICE)
    logger.writer = Recorder() if writer else None
    return logger


def compare_running(a, b, rnd):
    for field in ("cur_reward_sum", "cur_episode_length") + (("cur_ereward_sum", "cur_ireward_sum") if rnd else ()):
        assert torch.equal(getattr(a, field), getattr(b, field))


def compare_buffers(a, b, rnd):
    for field in ("rewbuffer", "lenbuffer") + (("erewbuffer", "irewbuffer") if rnd else ()):
        assert list(getattr(a, field)) == list(getattr(b, field))


def log(logger, it):
    out = StringIO()
    with redirect_stdout(out):
        logger.log(it, 0, 3, 0.5, 0.25, {"loss": 1.2}, 0.01, torch.ones(2, device=DEVICE), 0.1)
    return out.getvalue()


@pytest.mark.parametrize("mode", ["batch", "disabled", "rnd", "no_writer", "toggle"])
def test_episode_logging(mode):
    rnd, writer = mode == "rnd", mode != "no_writer"
    a, b = [make_logger(rnd=rnd, writer=writer) for _ in range(2)]
    if mode != "disabled":
        b._cenic_batch_episodes = True
    env = torch.arange(37, device=DEVICE)
    rewards = torch.empty(37, dtype=torch.float32, device=DEVICE)
    dones = torch.empty(37, dtype=torch.long, device=DEVICE)
    for it in range(3):
        with torch.inference_mode():
            for step in range(8):
                if mode == "toggle":
                    b._cenic_batch_episodes = step % 3 != 2
                # Flat first rollout, then simultaneous and consecutive exits,
                # enough for eviction from the two 100-entry rolling windows.
                rewards.copy_((env * 0.03125 - 0.5) + 0.1 * (it * 8 + step))
                dones.copy_((it > 0) & (((env + step + it) % 3 == 0) | (step == 4)))
                intrinsic = rewards * 0.375 if rnd else None
                a.process_env_step(rewards, dones, {"log": {"ok": torch.tensor(float(step))}}, intrinsic)
                b.process_env_step(rewards, dones, {"log": {"ok": torch.tensor(float(step))}}, intrinsic)
                rewards.fill_(-999.0)
                dones.fill_(1)
                compare_running(a, b, rnd)
                if mode in ("disabled", "rnd", "no_writer"):
                    compare_buffers(a, b, rnd)
        assert log(a, it) == log(b, it)
        compare_buffers(a, b, rnd)
        assert not b._cenic_episodes
        if writer:
            assert a.writer.entries == b.writer.entries
    assert len(b.rewbuffer) == (100 if writer else 0)


def test_no_step_reads_and_single_flush():
    logger = make_logger()
    logger._cenic_batch_episodes = True
    x = torch.ones(37, device=DEVICE)
    original_cpu = torch.Tensor.cpu
    calls = []

    def cpu(t, *args, **kwargs):
        calls.append(tuple(t.shape))
        return original_cpu(t, *args, **kwargs)

    with patch.object(torch.Tensor, "cpu", cpu), patch.object(torch.Tensor, "nonzero", side_effect=AssertionError):
        with torch.inference_mode():
            for _ in range(8):
                logger.process_env_step(x, x, {})
        assert calls == []
        log(logger, 0)
        assert calls == [(3, 37 * 8)]


class Rollout:
    device = DEVICE
    num_envs = 12
    num_actions = 2

    def __init__(self):
        self.cfg = {}
        self.x = torch.randn(self.num_envs, 5, device=DEVICE)

    def get_observations(self):
        return TensorDict({"policy": self.x.clone(), "critic": self.x[:, :2].clone()}, [self.num_envs])

    def step(self, actions):
        self.x[:, :2] += actions * 0.01
        done = torch.arange(self.num_envs, device=DEVICE) % 5 == 0
        return self.get_observations(), -self.x.square().sum(-1), done.long(), {"time_outs": done}


def train(enabled, normalize, destination, *, distribution=None, hook=False):
    torch.manual_seed(333)
    model = {"class_name": "MLPModel", "hidden_dims": [32, 16], "activation": "elu", "obs_normalization": True}
    cfg = {
        "num_steps_per_env": 6,
        "save_interval": 50,
        "obs_groups": {"actor": ["policy"], "critic": ["policy", "critic"]},
        "actor": dict(
            **model, distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3, "std_type": "log"}
        ),
        "critic": model,
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "normalize_advantage_per_mini_batch": normalize,
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
    }
    if distribution is not None:
        cfg["algorithm"]["entropy_coef"] = 0.0
        cfg["actor"]["distribution_cfg"].update(class_name=distribution, std_range=(0.05, 0.3))
    runner = OnPolicyRunner(Rollout(), cfg, device=DEVICE)
    if hook:
        runner.alg.actor.mlp[0].weight.register_hook(lambda g: g * 0.75)
    assert hasattr(runner.alg, "_cenic_fast_ppo")
    configure_ppo(runner, "IsaacContrib-MugHang-Trossen-Std-v0" if enabled else "other")
    assert runner.alg._cenic_fast_ppo == enabled
    epochs = []
    generate = runner.alg.storage.mini_batch_generator

    def record(batches, count):
        epochs.append(count)
        return generate(batches, count)

    runner.alg.storage.mini_batch_generator = record
    history = []
    runner.logger.log = lambda **kwargs: history.append((kwargs["loss_dict"], kwargs["learning_rate"]))
    steps = []
    if distribution is not None:
        # Check every Adam step. Comparing only the last loss can miss a
        # changed draw, learning-rate decision or clipped gradient.
        alg = runner.alg
        step = alg.optimizer.step

        def record_step():
            grads = [p.grad.clone() for module in (alg.actor, alg.critic) for p in module.parameters()]
            rng = torch.cuda.get_rng_state(DEVICE) if torch.device(DEVICE).type == "cuda" else torch.get_rng_state()
            result = step()
            steps.append((rng, grads, alg.learning_rate, copy.deepcopy(alg.save())))
            return result

        alg.optimizer.step = record_step
    original_update = runner.alg.update
    with profile_ppo(runner, "test", str(destination)):
        runner.learn(3)
    assert runner.alg.update == original_update
    report = json.loads(destination.read_text())
    assert report["iterations"] == 2 and report["transitions"] == 144
    assert report["wall_s"] > 0 and len(report["samples"]) == 2
    assert epochs == ([1] * 3 if enabled and not normalize else [5] * 3)
    expected = enabled and not normalize and distribution is not None and not hook
    assert report["shared_actor"] == (expected and os.environ.get("CENIC_PPO_SHARE", "1") == "1")
    assert len(steps) == (60 if distribution is not None else 0)
    return runner.alg.save(), runner.env.x, torch.get_rng_state(), history, steps


@pytest.mark.parametrize("normalize", [False, True])
def test_update(monkeypatch, tmp_path, normalize):
    monkeypatch.delenv("CENIC_FAST_PPO", raising=False)
    monkeypatch.setenv("CENIC_PPO_WARMUP", "1")
    a = train(False, normalize, tmp_path / "slow.json")
    b = train(True, normalize, tmp_path / "fast.json")
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("distribution", "hook", "normalize"),
    [
        ("GaussianDistribution", False, False),
        (BoundedGaussianDistribution, False, False),
        (BoundedGaussianDistribution, True, False),
        (BoundedGaussianDistribution, False, True),
    ],
)
def test_shared_actor(monkeypatch, tmp_path, distribution, hook, normalize):
    monkeypatch.delenv("CENIC_FAST_PPO", raising=False)
    monkeypatch.setenv("CENIC_PPO_WARMUP", "1")
    results = []
    for flag in ("0", "1"):
        monkeypatch.setenv("CENIC_PPO_SHARE", flag)
        results.append(train(True, normalize, tmp_path / f"{flag}.json", distribution=distribution, hook=hook))
    torch.testing.assert_close(*results, rtol=0, atol=0)


def test_elu_double_backward():
    """Include the negative tail, signed zeros, and both sides of zero."""
    from rsl_rl.algorithms.ppo import _ELU

    torch.manual_seed(29)
    x = torch.randn(257, 113, device=DEVICE)
    x[0, :7] = torch.tensor([-100.0, -20.0, -1e-8, -0.0, 0.0, 1e-8, 20.0], device=DEVICE)
    g, h = torch.randn_like(x, requires_grad=True), torch.randn_like(x)
    x.requires_grad_()

    def derivatives(activation):
        y = activation(x)
        (dx,) = torch.autograd.grad(y, x, g, create_graph=True)
        return y, dx, *torch.autograd.grad(dx, (x, g), h)

    before = derivatives(torch.nn.functional.elu)
    after = derivatives(_ELU.apply)
    for a, b in zip(before, after, strict=True):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))
