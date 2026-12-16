# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Re-film one world of a trained Trossen checkpoint from many cameras at high resolution and frame rate.

Two passes, so one simulated episode can be filmed any number of times:

  sim     rolls the deterministic policy the way ``record_fixed_step_artifacts.py`` does
          (the run's own step size, the termination-reset episode start) and saves every
          body transform after every physics step, with the same per-step telemetry.
  render  rebuilds the scene, replays the reset, and films the saved episode of one world.
          Body transforms are interpolated linearly in time between consecutive physics
          states: a frame that falls on a physics time shows the simulated state, a frame
          between two physics times shows the straight chord between them.

The solver is not bit-reproducible, so an episode cannot be simulated twice: from one
start the motion diverges after the first hard contact. ``--same_start W`` makes every
world begin the recorded episode from world W's start, so one run gives ``num_envs``
samples from that start to choose among.

No policy is trained or updated here.

USAGE (single line each, from the IsaacLab root)
  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/refilm_world_angles.py --mode sim --same_start 6 --run_dir logs/rsl_rl/trossen_mug_lift/<run> --task IsaacContrib-Lift-Mug-Trossen-v0 --out <dir>
  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/refilm_world_angles.py --mode render --states <dir>/states.npz --world 6 --run_dir logs/rsl_rl/trossen_mug_lift/<run> --task IsaacContrib-Lift-Mug-Trossen-v0 --out <dir>
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--mode", choices=("sim", "render"), required=True)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--run_dir", type=str, required=True)
parser.add_argument("--checkpoint", type=str, default="model_999.pt")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=0, help="sim: control steps recorded; 0 = one full episode.")
parser.add_argument("--env_spacing", type=float, default=4.0)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--warmup", type=int, default=5, help="Control steps run before the recorded episode.")
parser.add_argument("--out", type=str, required=True)
parser.add_argument(
    "--asset_root", type=str, default="", help="Checkout root holding the run's training-commit task assets."
)
parser.add_argument(
    "--same_start",
    type=int,
    default=-1,
    help="sim: every world starts the recorded episode from this world's start (its reset draws), so one run"
    " gives num_envs samples of the solver's run-to-run spread from that start. <0 keeps each world's own start.",
)
parser.add_argument("--states", type=str, default="", help="render: states.npz written by the sim pass.")
parser.add_argument("--world", type=int, default=0, help="render: the world filmed.")
parser.add_argument("--width", type=int, default=1920)
parser.add_argument("--height", type=int, default=1080)
parser.add_argument("--fps", type=int, default=240)
parser.add_argument("--crf", type=int, default=16)
parser.add_argument("--angles", type=str, default="", help="render: comma list; empty = every camera.")
parser.add_argument(
    "--still_times", type=str, default="", help="render: write JPEG stills at these times [s] instead of videos."
)
parser.add_argument("--prefix", type=str, default="", help="render: file name prefix.")
parser.add_argument("--max_frames", type=int, default=0, help="render: stop after this many frames (timing tests).")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)


def _run_step_overrides(run_dir: str) -> list[str]:
    """The run's own step: sim.dt, decimation and render_interval from its saved env cfg."""
    txt = open(os.path.join(run_dir, "params", "env.yaml")).read()
    dt = re.search(r"^sim:\n(?:  .*\n)*?  dt: (\S+)$", txt, re.M).group(1)
    dec = re.search(r"^decimation: (\S+)$", txt, re.M).group(1)
    return [f"env.sim.dt={dt}", f"env.decimation={dec}", f"env.sim.render_interval={dec}"]


STEP_OVERRIDES = _run_step_overrides(args_cli.run_dir)
sys.argv = [sys.argv[0]] + ["physics=newton"] + STEP_OVERRIDES + hydra_args

# camera: (what it aims at, offset of the eye from that point in world axes); the rig's
# front faces +x. "focus" is a fixed point between the object's start and the arm base,
# "object" and "gripper" follow that body through a slow filter.
CAMERAS = {
    "front": ("focus", (0.75, 0.0, 0.35)),
    "left": ("focus", (0.15, 0.70, 0.30)),
    "right": ("focus", (0.15, -0.70, 0.30)),
    "top": ("focus", (0.12, 0.0, 0.85)),
    "close": ("object", (0.30, 0.22, 0.12)),
    "front_left": ("focus", (0.58, 0.48, 0.34)),
    "front_right": ("focus", (0.58, -0.48, 0.34)),
    "front_high": ("focus", (0.55, 0.0, 0.70)),
    "front_low": ("focus", (0.80, 0.0, 0.04)),
    "right_low": ("focus", (0.10, -0.72, 0.08)),
    "right_high": ("focus", (0.10, -0.55, 0.65)),
    "back": ("focus", (-0.80, 0.0, 0.50)),
    "back_left": ("focus", (-0.60, 0.40, 0.55)),
    "back_right": ("focus", (-0.60, -0.40, 0.55)),
    "back_high": ("focus", (-0.45, 0.0, 0.80)),
    "wide": ("focus", (1.05, 0.70, 0.60)),
    "close_right": ("object", (0.30, -0.22, 0.12)),
    "close_low": ("object", (0.36, 0.0, 0.05)),
    "close_top": ("object", (0.04, 0.0, 0.42)),
    "gripper": ("gripper", (0.26, -0.20, 0.14)),
}
# share of the remaining distance a following camera closes per control period
FOLLOW_PER_CONTROL_STEP = 0.2

TASK_ASSET_DIR = os.path.join("source", "isaaclab_tasks", "isaaclab_tasks", "contrib")


def _remap_task_assets(cfg, root: str, _seen=None) -> None:
    """Point every task-local ``usd_path`` at the same relative file under ``root``."""
    _seen = set() if _seen is None else _seen
    if id(cfg) in _seen or cfg is None or isinstance(cfg, (str, int, float, bool)):
        return
    _seen.add(id(cfg))
    items = cfg.items() if isinstance(cfg, dict) else vars(cfg).items() if hasattr(cfg, "__dict__") else ()
    if isinstance(cfg, (list, tuple)):
        items = enumerate(cfg)
    for key, val in list(items):
        if key == "usd_path" and isinstance(val, str) and TASK_ASSET_DIR in val:
            new = os.path.join(root, TASK_ASSET_DIR, val.split(TASK_ASSET_DIR + os.sep, 1)[1])
            if not os.path.isfile(new):
                raise SystemExit(f"asset missing in {root}: {new}")
            setattr(cfg, key, new)
        else:
            _remap_task_assets(val, root, _seen)


class _TiedDraws:
    """While active, a random tensor drawn with one row per world carries world ``w``'s row in every row.

    The generator advances exactly as without it, so world ``w`` draws what it always drew;
    the other worlds receive the same values. ``calls`` counts the draws made while active,
    ``varied`` those whose rows were not all one value.
    """

    TORCH = ("rand", "randn", "randint", "rand_like", "randn_like", "normal", "bernoulli")
    TENSOR = ("uniform_", "normal_", "random_", "bernoulli_")

    def __init__(self, n: int, w: int, tie: bool = True):
        self.n, self.w, self.tie, self.calls, self.varied = n, w, tie, 0, 0

    def __enter__(self):
        import torch

        self._undo = []
        for owner, names in ((torch, self.TORCH), (torch.Tensor, self.TENSOR)):
            for name in names:
                fn = getattr(owner, name)
                own = name in vars(owner)
                self._undo.append((owner, name, fn, own))
                setattr(owner, name, self._wrap(fn))
        return self

    def _wrap(self, fn):
        import torch

        def drawn(*a, **k):
            t = fn(*a, **k)
            self.calls += 1
            # a draw whose rows all hold one value (a zero-width range) is not randomness
            if isinstance(t, torch.Tensor) and t.dim() >= 1 and t.shape[0] > 1 and bool((t != t[:1]).any()):
                self.varied += 1
            if self.tie and isinstance(t, torch.Tensor) and t.dim() >= 1 and t.shape[0] == self.n:
                t.copy_(t[self.w : self.w + 1].expand_as(t).clone())
            return t

        return drawn

    def __exit__(self, *exc):
        for owner, name, fn, own in self._undo:
            if own:
                setattr(owner, name, fn)
            else:
                delattr(owner, name)
        return False


def _worlds_alike(model, n: int, origins) -> list[str]:
    """Names of per-world physical parameter arrays that differ between worlds."""
    import numpy as np

    differ = []
    shape_world = model.shape_world.numpy()
    static = (model.shape_body.numpy() < 0) & (shape_world >= 0)
    for name in (
        "body_mass", "body_inertia", "body_com", "shape_material_mu", "shape_material_ke", "shape_material_kd",
        "shape_scale", "shape_transform", "joint_armature", "joint_friction", "joint_target_ke", "joint_target_kd",
        "joint_effort_limit", "joint_limit_lower", "joint_limit_upper",
    ):  # fmt: skip
        arr = getattr(model, name, None)
        if arr is None:
            continue
        a = arr.numpy().copy()
        if name.startswith("shape_") and len(a) == len(shape_world):
            if name == "shape_transform":
                # a shape fixed to the world is placed in world axes: compare it in its env frame
                a[static, :3] -= origins[shape_world[static]]
            a = a[shape_world >= 0]
        if len(a) == 0 or len(a) % n:
            differ.append(f"{name} (not per world)")
            continue
        a = a.reshape(n, -1)
        if not np.allclose(a, a[:1], rtol=1e-6, atol=1e-5 if name == "shape_transform" else 1e-9):
            differ.append(name)
    return differ


def _nearest_body(body_pos, points):
    """Index of the body sitting at each point; fails when no body is there."""
    import torch

    # explicit differences: cdist's expanded form loses millimetres in float32 at
    # world coordinates of several metres
    dist, idx = torch.linalg.vector_norm(points[:, None, :] - body_pos[None, :, :], dim=-1).min(dim=1)
    if float(dist.max()) > 1e-4:
        raise SystemExit(f"no body at a tracked point (nearest is {float(dist.max()):.4f} m away)")
    return idx


def main() -> int:
    import gymnasium as gym
    import numpy as np
    import torch
    import warp as wp
    from isaaclab_newton.physics import NewtonManager
    from isaaclab_visualizers.newton import NewtonVisualizerCfg
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs

    from isaaclab_tasks.contrib.trossen_mug_lift.mdp import _pad_force_mags
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    render = args_cli.mode == "render"

    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.scene.env_spacing = args_cli.env_spacing
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        # the reverse curriculum ends with bank starts along the whole approach path
        # (alpha_min 0); freeze it there, the distribution the final checkpoint trained on
        env_cfg.curriculum = None
        for name in vars(env_cfg.events):
            term = getattr(env_cfg.events, name)
            if term is not None and hasattr(term, "params") and "alpha_min" in term.params:
                term.params["alpha_min"] = 0.0
        env_cfg.sim.visualizer_cfgs = [
            NewtonVisualizerCfg(
                headless=True,
                window_width=args_cli.width if render else 640,
                window_height=args_cli.height if render else 480,
                enable_markers=False,
                focal_length=18.0,
            )
        ]
        if args_cli.asset_root:
            _remap_task_assets(env_cfg, args_cli.asset_root)

        # every USD the run trained on must be the one loaded now (the rig has a rails
        # and a no-rails variant chosen by TROSSEN_RAILS)
        def rel(paths):
            return {x.split(TASK_ASSET_DIR + os.sep, 1)[-1] for x in paths}

        from isaaclab.utils.io import dump_yaml

        os.makedirs(args_cli.out, exist_ok=True)
        trained = rel(
            re.findall(r"usd_path: (\S+\.usda?)", open(os.path.join(args_cli.run_dir, "params", "env.yaml")).read())
        )
        dump_yaml(os.path.join(args_cli.out, f"env_{args_cli.mode}.yaml"), env_cfg)
        loaded = rel(
            re.findall(r"usd_path: (\S+\.usda?)", open(os.path.join(args_cli.out, f"env_{args_cli.mode}.yaml")).read())
        )
        if trained != loaded:
            raise SystemExit(f"USD mismatch: trained {sorted(trained - loaded)} vs loaded {sorted(loaded - trained)}")

        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(
            wrapped, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=u.device
        )
        runner.load(os.path.join(args_cli.run_dir, args_cli.checkpoint))
        policy_model = runner.get_inference_policy(device=u.device)

        def policy(o):
            return policy_model(o, stochastic_output=False)

        viz = [v for v in u.sim.visualizers if hasattr(v, "render_rgb_array")][0]
        provider = viz._scene_data_provider
        scene = u.scene
        obj = scene["object"]
        robot = scene["robot"]
        sensors = scene.sensors
        fixture_sensor = next((sensors[n] for n in ("object_tree_contact",) if n in sensors), None)
        table_sensor = sensors["arm_table_contact"] if "arm_table_contact" in sensors else None
        ee_ids, _ = robot.find_bodies("follower_left_gripper_.*")
        origins = scene.env_origins.clone()
        n = u.num_envs
        dec = int(u.cfg.decimation)

        def body_q():
            return wp.to_torch(NewtonManager.get_state(provider).body_q)

        snaps: list = []
        recording = [False]
        sim_step = u.sim.step

        def step_and_snapshot(*a, **k):
            out = sim_step(*a, **k)
            if recording[0]:
                snaps.append(body_q().clone())
            return out

        u.sim.step = step_and_snapshot

        # training episodes begin at the reset step() issues on termination, not at
        # env.reset(): after a few control periods every world is timed out together.
        # The render pass replays this too, so reset-time randomisation matches.
        if render:
            saved = np.load(args_cli.states)
            same = int(saved["same_start"]) if "same_start" in saved else -1
        else:
            same = args_cli.same_start
        res = wrapped.get_observations()
        obs = res[0] if isinstance(res, tuple) else res
        with torch.inference_mode():
            for _ in range(args_cli.warmup):
                obs, _, _, _ = wrapped.step(policy(obs))
            u.episode_length_buf[:] = u.max_episode_length - 1
            with _TiedDraws(n, max(same, 0), tie=same >= 0):
                obs, _, dones, _ = wrapped.step(policy(obs))
            assert bool(dones.all()), "the forced time-out did not reset every world"
        if same >= 0:
            # the worlds are samples of one start only if they are the same system in
            # the same state: equal parameters, equal poses, equal observations
            differ = _worlds_alike(NewtonManager.get_model(), n, origins.cpu().numpy())
            o = obs["policy"] if hasattr(obs, "keys") and "policy" in obs.keys() else obs
            obs_gap = float((o - o[same : same + 1]).abs().max())
            q = body_q().clone().reshape(n, -1, 7)
            q[..., :3] -= origins[:, None, :]
            pose_gap = float((q - q[same : same + 1]).abs().max())
            print(
                f"[same_start] world {same}: parameters differing {differ}, observation gap {obs_gap:.2e}, pose gap {pose_gap:.2e}",
                flush=True,
            )
            if differ or obs_gap > 1e-4 or pose_gap > 1e-4:
                raise SystemExit("the worlds are not copies of one start")

        if not render:
            steps = args_cli.steps or int(u.max_episode_length)
            tel = {
                k: np.zeros((steps, n), np.float32)
                for k in ("pad_min", "pad_max", "obj_speed", "obj_z", "obj_tilt_cos", "pos_err", "fixture_f", "table_f")
            }
            tel["obj_pos"] = np.zeros((steps, n, 3), np.float32)
            tel["ee_pos"] = np.zeros((steps, n, 3), np.float32)
            for k in ("success", "success_phys", "done"):
                tel[k] = np.zeros((steps, n), bool)
            tel["term"] = np.zeros((steps, n), np.int8)
            term_names = list(u.termination_manager.active_terms)

            def force_mag(sensor):
                f = sensor.data.force_matrix_w
                f = f.torch if hasattr(f, "torch") else f
                if f is None:
                    f = sensor.data.net_forces_w
                    f = f.torch if hasattr(f, "torch") else f
                return torch.linalg.vector_norm(f, dim=-1).reshape(n, -1)

            cmd = u.command_manager.get_term("object_pose") if "object_pose" in u.command_manager.active_terms else None
            track_idx = None
            with torch.inference_mode():
                snaps.append(body_q().clone())
                recording[0] = True
                draws_no_reset = varied_no_reset = 0
                for t in range(steps):
                    with _TiedDraws(n, 0, tie=False) as draws:
                        obs, _, dones, _ = wrapped.step(policy(obs))
                    # a varied draw on a step where no world reset would be randomness
                    # inside an episode, which the tied start does not cover
                    if not bool(dones.any()):
                        draws_no_reset += draws.calls
                        varied_no_reset += draws.varied
                    pads = _pad_force_mags(u, "pad_object_contact")
                    tel["pad_min"][t] = pads.amin(1).nan_to_num(0).cpu().numpy()
                    tel["pad_max"][t] = pads.amax(1).nan_to_num(0).cpu().numpy()
                    if fixture_sensor is not None:
                        tel["fixture_f"][t] = force_mag(fixture_sensor).amax(1).cpu().numpy()
                    if table_sensor is not None:
                        tel["table_f"][t] = force_mag(table_sensor).amax(1).cpu().numpy()
                    p_w = obj.data.root_pos_w.torch
                    p = (p_w - origins).cpu().numpy()
                    q = obj.data.root_quat_w.torch
                    tel["obj_pos"][t] = p
                    tel["obj_z"][t] = p[:, 2]
                    tel["obj_tilt_cos"][t] = (1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2)).cpu().numpy()
                    tel["obj_speed"][t] = torch.linalg.vector_norm(obj.data.root_lin_vel_w.torch, dim=1).cpu().numpy()
                    ee_w = robot.data.body_pos_w.torch[:, ee_ids]
                    tel["ee_pos"][t] = (ee_w.mean(1) - origins).cpu().numpy()
                    if cmd is not None:
                        tel["pos_err"][t] = cmd.metrics["position_error"].cpu().numpy()
                        tel["success"][t] = cmd._succeeded.cpu().numpy() if hasattr(cmd, "_succeeded") else False
                        if hasattr(cmd, "_succeeded_phys"):
                            tel["success_phys"][t] = cmd._succeeded_phys.cpu().numpy()
                    if "task_complete" in term_names:
                        tel["success"][t] |= u.termination_manager.get_term("task_complete").cpu().numpy()
                    tel["done"][t] = dones.cpu().numpy().astype(bool)
                    for i, name in enumerate(term_names):
                        hit = u.termination_manager.get_term(name).cpu().numpy()
                        tel["term"][t][hit] = i + 1
                    if track_idx is None:
                        # which rows of body_q are the object and the gripper bodies
                        # the cameras follow, found where those assets report them
                        pos = body_q()[:, :3]
                        track_idx = {
                            "obj_body": _nearest_body(pos, p_w).cpu().numpy(),
                            "ee_bodies": _nearest_body(pos, ee_w.reshape(-1, 3)).reshape(n, -1).cpu().numpy(),
                            "base_pos": robot.data.root_pos_w.torch.cpu().numpy(),
                        }
                    if t % 30 == 0:
                        print(f"[sim] step {t}/{steps}", flush=True)
                recording[0] = False
            states = torch.stack(snaps).cpu().numpy().astype(np.float32)
            assert states.shape[0] == steps * dec + 1, states.shape
            np.savez_compressed(
                os.path.join(args_cli.out, "telemetry.npz"),
                term_names=np.array(term_names),
                dt=np.float32(u.step_dt),
                step_overrides=np.array(STEP_OVERRIDES),
                run_dir=np.array(args_cli.run_dir),
                **tel,
            )
            np.savez_compressed(
                os.path.join(args_cli.out, "states.npz"),
                body_q=states,
                body_world=NewtonManager.get_model().body_world.numpy(),
                origins=origins.cpu().numpy(),
                done=tel["done"],
                dec=np.int32(dec),
                step_dt=np.float32(u.step_dt),
                same_start=np.int32(args_cli.same_start),
                draws_no_reset=np.int32(draws_no_reset),
                varied_draws_no_reset=np.int32(varied_no_reset),
                **track_idx,
            )
            print(
                f"[sim] random draws on steps without a reset: {draws_no_reset}, of which varied: {varied_no_reset}",
                flush=True,
            )
            print(f"[sim] wrote {args_cli.out} ({states.shape[0]} states, {states.shape[1]} bodies)", flush=True)
            env.close()
            return 0

        # ---- render pass --------------------------------------------------------------
        d = np.load(args_cli.states)
        bq, done, w = d["body_q"], d["done"], args_cli.world
        s_dec, step_dt = int(d["dec"]), float(d["step_dt"])
        assert s_dec == dec and bq.shape[1] == body_q().shape[0], "states do not belong to this scene"
        ends = np.nonzero(done[:, w])[0]
        last = int(ends[0]) if len(ends) else done.shape[0] - 1
        n_states = (last + 1) * dec + 1
        phys_dt = step_dt / dec
        n_frames = int(round((last + 1) * step_dt * args_cli.fps)) + 1
        # a world that resets shows its new pose from the first physics state of the
        # next control period; its bodies hold across that interval instead of sweeping
        body_world = d["body_world"]
        hold = np.zeros((bq.shape[0] - 1, bq.shape[1]), bool)
        for t, v in zip(*np.nonzero(done)):
            if (t + 1) * dec < hold.shape[0]:
                hold[(t + 1) * dec, body_world == v] = True

        def pose_at(time: float) -> np.ndarray:
            x = min(time / phys_dt, n_states - 1)
            i = min(int(np.floor(x + 1e-9)), n_states - 2)
            a = np.where(hold[i], 0.0, x - i).astype(np.float32)[:, None]
            q0, q1 = bq[i], bq[i + 1]
            out = np.empty_like(q0)
            out[:, :3] = (1 - a) * q0[:, :3] + a * q1[:, :3]
            sign = np.where((q0[:, 3:] * q1[:, 3:]).sum(1, keepdims=True) < 0, -1.0, 1.0)
            rot = (1 - a) * q0[:, 3:] + a * sign * q1[:, 3:]
            out[:, 3:] = rot / np.linalg.norm(rot, axis=1, keepdims=True)
            return out

        names = [a for a in args_cli.angles.split(",") if a] or list(CAMERAS)
        obj_b, ee_b = int(d["obj_body"][w]), d["ee_bodies"][w]
        base = d["base_pos"][w]
        p0 = bq[dec, obj_b, :3]
        aim = {"focus": 0.65 * p0 + 0.35 * base + np.array([0.0, 0.0, 0.10])}
        follow = 1.0 - (1.0 - FOLLOW_PER_CONTROL_STEP) ** (1.0 / (step_dt * args_cli.fps))
        viewer = viz._viewer
        state = NewtonManager.get_model().state()
        W, H = args_cli.width, args_cli.height
        stills = [float(x) for x in args_cli.still_times.split(",") if x]
        pipes = {}
        if not stills:
            for name in names:
                cmdline = [
                    "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                    "-r", str(args_cli.fps), "-i", "-", "-an",
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                    "-c:v", "libx264", "-preset", "fast", "-crf", str(args_cli.crf), "-g", "60", "-threads", "6",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-movflags", "+faststart", os.path.join(args_cli.out, f"{args_cli.prefix}{name}.mp4"),
                ]  # fmt: skip
                pipes[name] = subprocess.Popen(cmdline, stdin=subprocess.PIPE)
        still_frames = {int(round(s * args_cli.fps)) for s in stills}
        spent = {"log": 0.0, "draw": 0.0, "read": 0.0, "encode": 0.0}
        for j in range(n_frames):
            q = pose_at(j / args_cli.fps)
            for kind, target in (("object", q[obj_b, :3]), ("gripper", q[ee_b, :3].mean(0))):
                aim[kind] = target.copy() if j == 0 else (1 - follow) * aim[kind] + follow * target
            if stills and j not in still_frames:
                continue
            t0 = time.perf_counter()
            state.body_q.assign(wp.array(q, dtype=wp.transform, device=state.body_q.device))
            # the scene is logged once per frame; each camera only redraws it
            viewer.begin_frame(j / args_cli.fps)
            viewer.log_state(state)
            spent["log"] += time.perf_counter() - t0
            for name in names:
                kind, off = CAMERAS[name]
                t0 = time.perf_counter()
                viz.set_camera_view(tuple(aim[kind] + np.array(off)), tuple(aim[kind]))
                viewer._update()
                t1 = time.perf_counter()
                img = viewer.get_frame().numpy()
                t2 = time.perf_counter()
                assert img.shape[0] >= H and img.shape[1] >= W, img.shape
                img = np.ascontiguousarray(img[:H, :W, :3])
                if stills:
                    import imageio

                    imageio.imwrite(
                        os.path.join(args_cli.out, f"{args_cli.prefix}{name}_{j / args_cli.fps:05.2f}s.jpg"),
                        img,
                        quality=90,
                    )
                else:
                    pipes[name].stdin.write(memoryview(img))
                t3 = time.perf_counter()
                spent["draw"] += t1 - t0
                spent["read"] += t2 - t1
                spent["encode"] += t3 - t2
            if j % 120 == 0:
                per = {k: round(1e3 * v / max(1, (j + 1) * len(names)), 2) for k, v in spent.items()}
                print(f"[render] frame {j}/{n_frames}  ms per camera frame {per}", flush=True)
            if args_cli.max_frames and j + 1 >= args_cli.max_frames:
                break
        failed = []
        for name, p in pipes.items():
            p.stdin.close()
            if p.wait() != 0:
                failed.append(name)
        if failed:
            raise SystemExit(f"ffmpeg failed for {failed}")
        print(f"[render] wrote {len(names)} cameras x {n_frames} frames to {args_cli.out}", flush=True)
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
