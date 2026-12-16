# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Whether a headless viewer changes the simulated trajectory of the rig-standard hang.

Seeded resets, then per control step and world: every robot joint position, the mug's and the tree's root pose in the
env frame, the action applied and the policy observation; once, the physics model's body masses and shape friction. The
first run drives a checkpoint's deterministic policy and stores its actions; later runs replay those actions open loop
(``--replay``), so the runs differ only in what the simulator does with identical inputs. A replay without a viewer
gives the run-to-run floor of the solver; a replay with the task config's viewer kept (``--keep_viz``, launched with
S2R_DEV_VIDEO=1) is the case under test. A world counts until its first termination in either run.

``--compare ref.npz other.npz [...]`` needs no simulator: per quantity, the largest difference from the reference over
the counted worlds at chosen steps, and per run the tree's slide over the table and the number of terminated worlds.

    ./isaaclab.sh -p scripts/probes/probe_viewer_effect.py --checkpoint <model.pt> --out a.npz --solver icf-adaptive physics=newton
    ./isaaclab.sh -p scripts/probes/probe_viewer_effect.py --replay a.npz --out b.npz --keep_viz --solver icf-adaptive physics=newton
    python scripts/probes/probe_viewer_effect.py --compare a.npz a2.npz b.npz
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-MugHang-Trossen-Std-v0")
parser.add_argument("--checkpoint", type=str, default="")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=180)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--replay", type=str, default="", help="replay the actions stored in this run's file")
parser.add_argument("--keep_viz", action="store_true", help="keep the visualizers the task config asks for")
parser.add_argument("--out", type=str, default="")
parser.add_argument(
    "--dump_model",
    type=str,
    default="",
    help="write world 0's per-body and per-shape model arrays after the first reset, then stop",
)
parser.add_argument(
    "--compare", type=str, nargs="+", default=None, help="reference file, then the files to set against it"
)

QUANTITIES = ("joint_pos", "mug_pose", "tree_pose", "obs", "body_mass", "shape_mu")


def compare(paths: list[str]) -> int:
    import numpy as np

    runs = [np.load(p) for p in paths]
    ref = runs[0]
    t_all = ref["joint_pos"].shape[0]
    marks = [t for t in (0, 1, 2, 5, 10, 20, 40, 80, 120, t_all - 1) if t < t_all]
    for p, r in zip(paths, runs):
        slide = np.linalg.norm(r["tree_pose"][-1, :, :2] - r["tree_pose"][0, :, :2], axis=-1)
        alive = ~r["done"][-1]
        print(
            f"[viewer-effect] {p}: viewers {r['visualizers'].tolist()}, terminated worlds {int(r['done'][-1].sum())}/{alive.size},"
            f" tree slide over the run, worlds still running, median {np.median(slide[alive]) if alive.any() else float('nan'):.4f}"
            f" p90 {np.quantile(slide[alive], 0.9) if alive.any() else float('nan'):.4f} m",
            flush=True,
        )
    for p, r in zip(paths[1:], runs[1:]):
        print(
            f"[viewer-effect] {p} against {paths[0]}: largest difference over the counted worlds at steps {marks}",
            flush=True,
        )
        for name in QUANTITIES:
            a, b = ref[name], r[name]
            if a.shape != b.shape:
                print(f"[viewer-effect]   {name}: shapes differ {a.shape} {b.shape}", flush=True)
                continue
            if name in ("body_mass", "shape_mu"):
                print(f"[viewer-effect]   {name}: {float(np.abs(a - b).max()):.3e}", flush=True)
                continue
            row = []
            for t in marks:
                ok = ~(ref["done"][t] | r["done"][t])
                row.append(float(np.abs(a[t][ok] - b[t][ok]).max()) if ok.any() else float("nan"))
            print(f"[viewer-effect]   {name}: " + " ".join(f"{v:.2e}" for v in row), flush=True)
    return 0


if "--compare" in sys.argv:
    sys.exit(compare(parser.parse_args().compare))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main() -> int:
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab_newton.physics import NewtonManager
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs

    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        # identical inputs in every run: no observation noise, no curriculum state
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.curriculum = None
        if not args_cli.keep_viz:
            env_cfg.sim.visualizer_cfgs = []
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        env_w = RslRlVecEnvWrapper(env)
        replay = None
        if args_cli.replay:
            replay = torch.as_tensor(np.load(args_cli.replay)["action"], device=dev)
            assert replay.shape[1] == n, "the replayed run has another number of worlds"
        else:
            runner = OnPolicyRunner(
                env_w, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=dev
            )
            runner.load(args_cli.checkpoint)
            policy = runner.get_inference_policy(device=dev)
        robot, obj, tree = u.scene["robot"], u.scene["object"], u.scene["tree"]
        origins = u.scene.env_origins
        viewers = [type(v).__name__ for v in u.sim.visualizers]
        print(f"[viewer-effect] visualizers {viewers}, continuous rendering {bool(u.sim.is_rendering)}", flush=True)

        def pose(asset):
            return torch.cat([asset.data.root_pos_w.torch - origins, asset.data.root_quat_w.torch], dim=-1)

        model = NewtonManager.get_model()
        if args_cli.dump_model:
            import warp as wp

            dump = {}
            for prefix, count, world_attr in (
                ("shape_", model.shape_count, "shape_world"),
                ("body_", model.body_count, "body_world"),
            ):
                world = getattr(model, world_attr).numpy()
                keep = world == 0
                labels = getattr(model, prefix + "label", None) or getattr(model, prefix + "key", None)
                dump[prefix + "labels"] = np.array([labels[i] for i in np.nonzero(keep)[0]], dtype=str)
                dump[prefix + "global_count"] = np.array([int((world < 0).sum()), int(count)])
                for name in sorted(dir(model)):
                    arr = getattr(model, name, None) if name.startswith(prefix) else None
                    if isinstance(arr, wp.array) and arr.shape[0] == count:
                        dump[name] = arr.numpy()[keep]
            np.savez(args_cli.dump_model, **dump)
            print(
                f"[viewer-effect] model: {model.shape_count} shapes, {model.body_count} bodies; world 0 written to {args_cli.dump_model}",
                flush=True,
            )
            env.close()
            return 0
        log = {k: [] for k in ("joint_pos", "mug_pose", "tree_pose", "obs", "action", "done")}
        done_ever = torch.zeros(n, dtype=torch.bool, device=dev)
        obs = env_w.get_observations()
        steps = args_cli.steps if replay is None else min(args_cli.steps, replay.shape[0])
        for t in range(steps):
            with torch.inference_mode():
                act = replay[t] if replay is not None else policy(obs)
                log["joint_pos"].append(robot.data.joint_pos.torch.clone())
                log["mug_pose"].append(pose(obj))
                log["tree_pose"].append(pose(tree))
                log["obs"].append(obs["policy"].clone())
                log["action"].append(act.clone())
                log["done"].append(done_ever.clone())
                obs, _, dones, _ = env_w.step(act)
            done_ever |= dones.bool()
        out = {k: torch.stack(v).cpu().numpy() for k, v in log.items()}
        out["body_mass"] = model.body_mass.numpy().copy()
        out["shape_mu"] = model.shape_material_mu.numpy().copy()
        out["visualizers"] = np.array(viewers, dtype=str)
        print(f"[viewer-effect] {steps} steps, terminated worlds {int(done_ever.sum())}/{n}", flush=True)
        if args_cli.out:
            np.savez(args_cli.out, **out)
        env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
