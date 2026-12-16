# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-kernel GPU-time decomposition of the adaptive march (§4.2 cost split).

Rolls a frozen policy to a grasp-heavy state, then records CUDA kernel
activity (Warp's timing capture) over a few control steps and aggregates
elapsed GPU time into the buckets the change decisions need:

  factorize    blocked Cholesky — the share Hessian reuse (CENIC §VI-C) can cut
  linesearch   the exact-root tile kernel
  assembly     gradient / patch-quantity / dof-constraint evaluation
  freemotion   CRB, Jacobians, dynamics matrix, tau, momentum residual
  patches      contact grouping / scatter / finalize
  collide      Newton narrow/broad phase (the re-query cost)
  other        everything else (integrate, commits, controller, copies)

Kernel-time shares are valid with graphs off (launch overhead is host-side
and excluded from CUDA activity timing); absolute wall time is NOT reported —
measure that separately under capture.

USAGE (single line, from the IsaacLab root)
  ./isaaclab.sh -p scripts/probes/probe_march_cost.py --checkpoint <model.pt> --num_envs 1024 --warm_steps 35 --timed_steps 3 --viz none --out /tmp/march_cost.json
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-Lift-Mug-Trossen-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--warm_steps", type=int, default=35, help="Control steps to reach the grasp-heavy regime.")
parser.add_argument("--timed_steps", type=int, default=3, help="Control steps recorded with kernel timing.")
parser.add_argument("--top", type=int, default=25, help="Top-N kernels listed individually.")
parser.add_argument("--out", type=str, default=None)
parser.add_argument("--seed", type=int, default=42)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

import warp as wp  # noqa: E402

BUCKETS = (
    ("factorize", ("cholesky", "factor")),
    ("linesearch", ("ls_solve", "linesearch", "ls_dof", "ls_pair")),
    (
        "assembly",
        (
            "assemble_gradient",
            "eval_patch_quantities",
            "build_dof_constraints",
            "reduce_patch",
            "newton_step",
            "update_active",
            "scale_and_tolerance",
        ),
    ),
    (
        "freemotion",
        (
            "free_motion",
            "rigid_tau",
            "dynamics_matrix",
            "jacobian",
            "momentum",
            "rigid_id",
            "spatial_velocities",
            "mass",
        ),
    ),
    ("patches", ("patch", "scatter_pairs", "contact_material", "finalize")),
    (
        "collide",
        ("broad", "narrow", "bvh", "sap_", "collide", "contact_kernel", "triangle", "mesh", "sdf", "aabb", "midphase"),
    ),
    (
        "integrate",
        (
            "integrate",
            "commit",
            "adapt_dt",
            "stage_dt",
            "error_norm",
            "seed_half",
            "march",
            "open_frame",
            "fill",
            "copy",
            "zero",
            "reset",
        ),
    ),
)


def bucket_of(name: str) -> str:
    low = name.lower()
    for bucket, keys in BUCKETS:
        if any(k in low for k in keys):
            return bucket
    return "other"


def main() -> int:
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs

    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, "icf-adaptive")
        env_cfg.sim.physics.use_cuda_graph = False
        control_hz = 1.0 / (env_cfg.sim.dt * env_cfg.decimation)
        env_cfg.episode_length_s = (args_cli.warm_steps + args_cli.timed_steps + 10) / control_hz
        env = gym.make(args_cli.task, cfg=env_cfg)
        env_w = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(
            env_w, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=str(env.unwrapped.device)
        )
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=str(env.unwrapped.device))
        obs, _ = env_w.reset()
        with torch.inference_mode():
            for _ in range(args_cli.warm_steps):
                obs, _, _, _ = env_w.step(policy(obs))
        wp.synchronize()
        from isaaclab_newton.physics.newton_manager import NewtonManager

        solver = NewtonManager._solver
        model = NewtonManager._model
        pipe = getattr(solver, "_collision_pipeline", None)
        print("\n================ COLLISION CAPACITIES vs USE ================")
        print("solver", type(solver).__name__, " pipeline", type(pipe).__name__)
        W = int(getattr(model, "world_count", args_cli.num_envs))
        st = model.shape_type.numpy()
        sw = model.shape_world.numpy()
        import collections

        print(
            "shape types (world 0):",
            dict(collections.Counter(int(t) for t, w in zip(st, sw) if w == 0)),
            " total shapes",
            len(st),
        )
        src_list = getattr(model, "shape_source", None)
        tris = []
        if src_list is not None:
            for i, s in enumerate(src_list):
                if s is not None and sw[i] == 0 and hasattr(s, "indices"):
                    tris.append((i, int(len(s.indices) // 3)))
        print("mesh shapes in world 0 (shape_idx, triangles):", tris)
        for name in ("_rigid_contact_max", "max_triangle_pairs", "rigid_contact_max"):
            if hasattr(pipe, name):
                print(f"pipeline.{name} =", getattr(pipe, name))
        bp = getattr(pipe, "broad_phase", None)
        for name in ("max_candidate_pairs", "_max_candidate_pairs", "max_pairs"):
            if hasattr(bp, name):
                print(f"broad_phase.{name} =", getattr(bp, name))
        for name in ("candidate_pair_count", "_candidate_pair_count"):
            a = getattr(pipe, name, None) or getattr(bp, name, None)
            if a is not None:
                print(f"{name} =", a.numpy())
        npz = getattr(pipe, "narrow_phase", None)
        if npz is not None:
            print("narrow_phase.total_num_threads =", npz.total_num_threads, " num_tile_blocks =", npz.num_tile_blocks)
            print("narrow_phase.max_triangle_pairs =", getattr(npz, "max_triangle_pairs", None))
            for name in (
                "mesh_plane_block_counts",
                "mesh_mesh_block_counts",
                "triangle_pairs",
                "shape_pairs_mesh_plane",
            ):
                a = getattr(npz, name, None)
                print(f"narrow_phase.{name} capacity =", None if a is None else a.shape[0])
            for name in ("triangle_pairs_count", "shape_pairs_mesh_plane_count"):
                a = getattr(npz, name, None)
                print(f"narrow_phase.{name} =", None if a is None else a.numpy())
            red = getattr(npz, "global_contact_reducer", None)
            if red is not None:
                for name in ("capacity", "hashtable_size", "max_contacts", "num_active", "active_count"):
                    if hasattr(red, name):
                        v = getattr(red, name)
                        print(f"reducer.{name} =", v.numpy() if hasattr(v, "numpy") else v)
                for k, v in vars(red).items():
                    if hasattr(v, "shape") and hasattr(v, "dtype"):
                        print(
                            f"  reducer.{k}: shape {tuple(v.shape)} {v.dtype.__name__ if hasattr(v.dtype, '__name__') else v.dtype}"
                        )
        for holder in (NewtonManager, solver):
            for name in ("_contacts", "contacts", "_march_contacts"):
                c = getattr(holder, name, None)
                if c is not None and hasattr(c, "rigid_contact_count"):
                    n = int(c.rigid_contact_count.numpy()[0])
                    print(
                        f"{holder.__name__ if hasattr(holder, '__name__') else type(holder).__name__}.{name}.rigid_contact_count = {n}  per world {n / W:.1f}  capacity {c.rigid_contact_max if hasattr(c, 'rigid_contact_max') else '?'}"
                    )
        print("==============================================================\n")
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
