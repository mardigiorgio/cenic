# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Multi-angle replay of a trained Trossen checkpoint, with per-world physics telemetry.

Rolls the deterministic policy of one training run under that run's own step size
(``env.sim.dt`` / ``env.decimation`` read from ``params/env.yaml``) and records, for
every world and every control step:

  * frames from several Newton-viewer cameras aimed at that world,
  * the task's success state, the pad forces on the object (min and max over pads),
    the object pose and speed, the arm-table and object-fixture contact forces.

Clips go to ``<out>/w<world>_<angle>.mp4``; telemetry to
``telemetry.npz``. ``make_artifact_clips.py`` classifies each episode and writes the
labelled clips. No policy is trained or updated here.

USAGE (single line, from the IsaacLab root)
  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/record_fixed_step_artifacts.py --run_dir logs/rsl_rl/trossen_mug_lift/<run> --task IsaacContrib-Lift-Mug-Trossen-v0 --out <dir>
"""

from __future__ import annotations

import argparse
import os
import re
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--run_dir", type=str, required=True)
parser.add_argument("--checkpoint", type=str, default="model_999.pt")
parser.add_argument("--solver", type=str, default="icf")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--render_envs", type=int, default=16, help="Worlds filmed (the first N).")
parser.add_argument("--steps", type=int, default=0, help="0 = one full episode.")
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--height", type=int, default=480)
parser.add_argument("--angles", type=str, default="front,left,right,top,close")
parser.add_argument("--bank_fraction", type=float, default=-1.0, help="<0 keeps the trained value.")
parser.add_argument("--env_spacing", type=float, default=4.0)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--warmup", type=int, default=5, help="Control steps run before the recorded episode.")
parser.add_argument("--corruption", action="store_true", help="Keep the trained observation noise.")
parser.add_argument("--stochastic", action="store_true", help="Sample actions from the trained Gaussian.")
parser.add_argument("--out", type=str, required=True)
parser.add_argument(
    "--asset_root",
    type=str,
    default="",
    help="Checkout root holding the task assets as of the run's training commit; task USDs are loaded from there.",
)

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

# camera offsets from the filmed point, world axes; the rig's front faces +x
ANGLES = {
    "front": (0.75, 0.0, 0.35),
    "left": (0.15, 0.70, 0.30),
    "right": (0.15, -0.70, 0.30),
    "top": (0.12, 0.0, 0.85),
    "close": (0.30, 0.22, 0.12),
}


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


def main() -> int:
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab_visualizers.newton import NewtonVisualizerCfg
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs

    from isaaclab_tasks.contrib.trossen_mug_lift.mdp import _pad_force_mags
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    angles = [a for a in args_cli.angles.split(",") if a]

    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.scene.env_spacing = args_cli.env_spacing
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = args_cli.corruption
        # the reverse curriculum ends with bank starts along the whole approach
        # path (alpha_min 0); freeze it there, the distribution the final
        # checkpoint trained on
        env_cfg.curriculum = None
        for name in vars(env_cfg.events):
            term = getattr(env_cfg.events, name)
            if term is not None and hasattr(term, "params") and "alpha_min" in term.params:
                term.params["alpha_min"] = 0.0
        if args_cli.bank_fraction >= 0.0:
            for name in vars(env_cfg.events):
                term = getattr(env_cfg.events, name)
                if term is not None and hasattr(term, "params") and "bank_fraction" in term.params:
                    term.params["bank_fraction"] = args_cli.bank_fraction
        env_cfg.sim.visualizer_cfgs = [
            NewtonVisualizerCfg(
                headless=True,
                window_width=args_cli.width,
                window_height=args_cli.height,
                enable_markers=False,
                focal_length=18.0,
            )
        ]

        if args_cli.asset_root:
            _remap_task_assets(env_cfg, args_cli.asset_root)

        # every USD the run trained on must be the one loaded now (the rig has a
        # rails and a no-rails variant chosen by TROSSEN_RAILS)
        def rel(paths):
            return {x.split(TASK_ASSET_DIR + os.sep, 1)[-1] for x in paths}

        trained = rel(
            re.findall(r"usd_path: (\S+\.usda?)", open(os.path.join(args_cli.run_dir, "params", "env.yaml")).read())
        )
        from isaaclab.utils.io import dump_yaml

        os.makedirs(args_cli.out, exist_ok=True)
        dump_yaml(os.path.join(args_cli.out, "env_replay.yaml"), env_cfg)
        loaded = rel(re.findall(r"usd_path: (\S+\.usda?)", open(os.path.join(args_cli.out, "env_replay.yaml")).read()))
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
            return policy_model(o, stochastic_output=args_cli.stochastic)

        viz = [v for v in u.sim.visualizers if hasattr(v, "render_rgb_array")][0]
        scene = u.scene
        obj = scene["object"]
        robot = scene["robot"]
        sensors = scene.sensors
        pad_sensor = sensors["pad_object_contact"]
        fixture_sensor = next((sensors[n] for n in ("object_tree_contact",) if n in sensors), None)
        table_sensor = sensors["arm_table_contact"] if "arm_table_contact" in sensors else None
        ee_ids, _ = robot.find_bodies("follower_left_gripper_.*")
        origins = scene.env_origins.clone()

        steps = args_cli.steps or int(u.max_episode_length)
        n, nr = u.num_envs, min(args_cli.render_envs, u.num_envs)
        tel = {
            k: np.zeros((steps, n), np.float32)
            for k in ("pad_min", "pad_max", "obj_speed", "obj_z", "obj_tilt_cos", "pos_err", "fixture_f", "table_f")
        }
        tel["obj_pos"] = np.zeros((steps, n, 3), np.float32)
        tel["ee_pos"] = np.zeros((steps, n, 3), np.float32)
        tel["success"] = np.zeros((steps, n), bool)
        tel["success_phys"] = np.zeros((steps, n), bool)
        tel["done"] = np.zeros((steps, n), bool)
        tel["term"] = np.zeros((steps, n), np.int8)
        term_names = list(u.termination_manager.active_terms)
        import imageio

        os.makedirs(args_cli.out, exist_ok=True)
        fps = max(1, round(1.0 / u.step_dt))
        writers = {
            (a, w): imageio.get_writer(
                os.path.join(args_cli.out, f"w{w:02d}_{a}.mp4"),
                fps=fps,
                codec="libx264",
                quality=8,
                macro_block_size=16,
            )
            for a in angles
            for w in range(nr)
        }
        focus = None

        def force_mag(sensor):
            f = sensor.data.force_matrix_w
            f = f.torch if hasattr(f, "torch") else f
            if f is None:
                f = sensor.data.net_forces_w
                f = f.torch if hasattr(f, "torch") else f
            return torch.linalg.vector_norm(f, dim=-1).reshape(n, -1)

        cmd = u.command_manager.get_term("object_pose") if "object_pose" in u.command_manager.active_terms else None

        # training episodes begin at the reset step() issues on termination, not
        # at env.reset(): after a few control periods, every world is timed out
        # together so the recorded episode starts the way training's did
        res = wrapped.get_observations()
        obs = res[0] if isinstance(res, tuple) else res
        with torch.inference_mode():
            for _ in range(args_cli.warmup):
                obs, _, _, _ = wrapped.step(policy(obs))
            u.episode_length_buf[:] = u.max_episode_length - 1
            obs, _, dones, _ = wrapped.step(policy(obs))
            assert bool(dones.all()), "the forced time-out did not reset every world"
        with torch.inference_mode():
            for t in range(steps):
                obs, _, dones, _ = wrapped.step(policy(obs))
                pads = _pad_force_mags(u, "pad_object_contact")
                tel["pad_min"][t] = pads.amin(1).nan_to_num(0).cpu().numpy()
                tel["pad_max"][t] = pads.amax(1).nan_to_num(0).cpu().numpy()
                if fixture_sensor is not None:
                    tel["fixture_f"][t] = force_mag(fixture_sensor).amax(1).cpu().numpy()
                if table_sensor is not None:
                    tel["table_f"][t] = force_mag(table_sensor).amax(1).cpu().numpy()
                p = (obj.data.root_pos_w.torch - origins).cpu().numpy()
                q = obj.data.root_quat_w.torch
                tel["obj_pos"][t] = p
                tel["obj_z"][t] = p[:, 2]
                tel["obj_tilt_cos"][t] = (1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2)).cpu().numpy()
                tel["obj_speed"][t] = torch.linalg.vector_norm(obj.data.root_lin_vel_w.torch, dim=1).cpu().numpy()
                tel["ee_pos"][t] = (robot.data.body_pos_w.torch[:, ee_ids].mean(1) - origins).cpu().numpy()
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
                # film: a fixed frame per world between the object's start and the arm
                # base, the close camera following the object with a slow filter
                o = origins.cpu().numpy()
                if focus is None:
                    base = (robot.data.root_pos_w.torch - origins).cpu().numpy()
                    focus = 0.65 * p + 0.35 * base + o + np.array([0.0, 0.0, 0.10])
                    track = p + o
                track = 0.8 * track + 0.2 * (p + o)
                for a in angles:
                    off = np.array(ANGLES[a])
                    for w in range(nr):
                        aim = track[w] if a == "close" else focus[w]
                        viz.set_camera_view(tuple(aim + off), tuple(aim))
                        viz.step(0.0)
                        writers[(a, w)].append_data(viz.render_rgb_array()[: args_cli.height, : args_cli.width, :3])
                if t % 10 == 0:
                    print(f"[rec] step {t}/{steps}", flush=True)

        for wr in writers.values():
            wr.close()
        np.savez_compressed(
            os.path.join(args_cli.out, "telemetry.npz"),
            term_names=np.array(term_names),
            dt=np.float32(u.step_dt),
            step_overrides=np.array(STEP_OVERRIDES),
            run_dir=np.array(args_cli.run_dir),
            **tel,
        )
        print(f"[rec] wrote {args_cli.out}", flush=True)
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
