# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Trace a frozen lift policy step by step to locate the goal->dip->relift cycle.

Per env step it records the object's height above its rest height, the
object-to-goal error, the mug's upright cosine (two conventions, printed at
step 0 as a sanity check against the mdp's own formula), the opposed-grasp
flag, the weakest pad force, every reward term's step value and the dones.
It then finds every DIP (goal reached, then the object drops >= dip_m while
the episode continues) and classifies each by what preceded it: a tilt past
the success gate, a broken grasp, or neither (the arm lowers a held, upright
mug on its own), and by what each reward term paid during the dip versus
the at-goal steps just before it.

  ./isaaclab.sh -p scripts/probes/probe_lift_cycle.py --solver icf-adaptive \
      --checkpoint logs/rsl_rl/trossen_mug_lift/<run>/model_999.pt --num_envs 16 --steps 450 --viz none physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-Lift-Mug-Trossen-v0")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=450)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--dip_m", type=float, default=0.03, help="Height loss that counts as a dip [m].")
parser.add_argument("--goal_m", type=float, default=0.05, help="Object-to-goal error that counts as at-goal [m].")
parser.add_argument("--dt", type=float, default=None, help="Override env.sim.dt (fixed rungs).")
parser.add_argument(
    "--decimation", type=int, default=None, help="Override env.decimation and render_interval (fixed rungs)."
)
parser.add_argument("--out", type=str, default=None)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main() -> int:
    import gymnasium as gym
    import torch

    from isaaclab.utils.math import combine_frame_transforms, quat_apply

    from isaaclab_tasks.contrib.trossen_mug_lift import mdp
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        apply_solver_choice(env_cfg, args_cli.solver)
        if args_cli.dt is not None:
            env_cfg.sim.dt = args_cli.dt
        if args_cli.decimation is not None:
            env_cfg.decimation = args_cli.decimation
            env_cfg.sim.render_interval = args_cli.decimation
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped

        from rsl_rl.runners import OnPolicyRunner

        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs

        env_w = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = OnPolicyRunner(
            env_w, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=str(u.device)
        )
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=str(u.device))

        robot = u.scene["robot"]
        obj = u.scene["object"]
        terms = list(u.reward_manager.active_terms)
        N, S = args_cli.num_envs, args_cli.steps
        z = torch.zeros(S, N)
        err = torch.zeros(S, N)
        up_mdp = torch.zeros(S, N)
        up_wxyz = torch.zeros(S, N)
        held = torch.zeros(S, N)
        fmin = torch.zeros(S, N)
        rew = torch.zeros(S, N, len(terms))
        done = torch.zeros(S, N)
        jpos = torch.zeros(S, N, robot.data.joint_pos.torch.shape[1])
        joint_names = list(robot.joint_names)
        zhat = torch.tensor([[0.0, 0.0, 1.0]], device=u.device).expand(N, -1)

        obs, _ = env_w.reset()
        metric_log: dict[str, list[float]] = {}
        with torch.inference_mode():
            for i in range(S):
                actions = policy(obs)
                obs, _, dones, extras = env_w.step(actions)
                for k, v in (extras.get("log") or {}).items():
                    if k.startswith("Metrics/") and ("success" in k or "pad_force" in k):
                        metric_log.setdefault(k, []).append(float(v))
                cmd = u.command_manager.get_command("object_pose")
                des, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, cmd[:, :3])
                p = obj.data.root_pos_w.torch
                q = obj.data.root_quat_w.torch
                z[i] = (p[:, 2] - u.scene.env_origins[:, 2]).cpu()
                err[i] = torch.linalg.vector_norm(des - p, dim=1).cpu()
                up_mdp[i] = (1.0 - 2.0 * (q[:, 0] * q[:, 0] + q[:, 1] * q[:, 1])).cpu()
                up_wxyz[i] = quat_apply(q, zhat)[:, 2].cpu()
                held[i] = mdp.opposed_grasp(u, "pad_object_contact", 0.01).float().cpu()
                fmin[i] = mdp._pad_force_mags(u, "pad_object_contact").amin(dim=1).cpu()
                rew[i] = u.reward_manager._step_reward.cpu()
                done[i] = dones.float().cpu()
                jpos[i] = robot.data.joint_pos.torch.cpu()
                if i == 0:
                    print(
                        f"[check] step-0 upright cosine: mdp formula {up_mdp[0].mean():.3f}  quat_apply(wxyz) {up_wxyz[0].mean():.3f}"
                        f"  (mug resting on the table should read ~1.0)"
                    )
        if metric_log:
            print(
                "[metric] logged at episode resets (mean over resets): "
                + ", ".join(f"{k.replace('Metrics/', '')} {sum(v) / len(v):.3f}" for k, v in sorted(metric_log.items()))
            )
        env.close()

    # ---------------------------------------------------------------- analysis
    up = up_wxyz if abs(float(up_wxyz[0].mean()) - 1.0) < abs(float(up_mdp[0].mean()) - 1.0) else up_mdp
    t_success = terms.index("success") if "success" in terms else None
    episodes = 0
    reached = 0
    dips = []
    at_goal_steps = 0
    at_goal_rew = torch.zeros(len(terms))
    for e in range(N):
        start = 0
        for s in range(S):
            if done[s, e] > 0 or s == S - 1:
                end = s  # the reset happened inside step s; state at s is post-reset
                seg = slice(start, end)
                if end - start > 5:
                    episodes += 1
                    ez, ee, eu, eh = z[seg, e], err[seg, e], up[seg, e], held[seg, e]
                    goal = (ee < args_cli.goal_m).nonzero().flatten()
                    if len(goal) > 0:
                        reached += 1
                        at_goal_steps += len(goal)
                        at_goal_rew += rew[seg, e][goal].sum(dim=0)
                        g0 = int(goal[0])
                        k = g0
                        zmax = float(ez[k])
                        while k < len(ez):
                            if float(ez[k]) > zmax:
                                zmax = float(ez[k])
                            if zmax - float(ez[k]) >= args_cli.dip_m:
                                onset = k
                                while onset > 0 and float(ez[onset - 1]) > float(ez[onset]):
                                    onset -= 1
                                j = k
                                zmin = float(ez[k])
                                while j < len(ez) and float(ee[j]) >= args_cli.goal_m:
                                    zmin = min(zmin, float(ez[j]))
                                    j += 1
                                pre = slice(max(onset - 10, 0), onset)
                                dip = slice(onset, min(j, len(ez)))
                                dips.append(
                                    {
                                        "env": e,
                                        "episode_start": start,
                                        "onset": start + onset,
                                        "relift": start + j if j < len(ez) else None,
                                        "depth_m": round(zmax - zmin, 3),
                                        "steps": int(dip.stop - dip.start),
                                        "tilt_before": bool((eu[pre] < 0.87).any()) if onset > 0 else False,
                                        "grasp_break_before": bool((eh[pre] < 0.5).any()) if onset > 0 else False,
                                        "held_during_frac": round(float(eh[dip].mean()), 2),
                                        "up_min_during": round(float(eu[dip].min()), 3),
                                        "fmin_before_N": round(float(fmin[seg, e][pre].min()), 3)
                                        if onset > 0
                                        else None,
                                        "rew_during_per_step": {
                                            t: round(float(rew[seg, e][dip][:, i].mean()), 3)
                                            for i, t in enumerate(terms)
                                        },
                                        "rew_before_per_step": {
                                            t: round(float(rew[seg, e][pre][:, i].mean()), 3)
                                            for i, t in enumerate(terms)
                                        }
                                        if onset > 0
                                        else None,
                                    }
                                )
                                if j >= len(ez):
                                    break
                                k = j
                                zmax = float(ez[k])
                                continue
                            k += 1
                start = s + 1
    print(
        f"\n[cycle] {episodes} episodes, {reached} reached the goal (err < {args_cli.goal_m} m), {len(dips)} dips of >= {args_cli.dip_m} m after reaching it"
    )
    if reached:
        print(f"[cycle] episodes with >=1 dip: {len(set((d['env'], d['episode_start']) for d in dips))} / {reached}")
        print(
            "[cycle] per-term reward per step over at-goal steps: "
            + ", ".join(f"{t} {float(at_goal_rew[i] / max(at_goal_steps, 1)):.3f}" for i, t in enumerate(terms))
        )
    hfrac = float(held.mean())
    gsteps = err < args_cli.goal_m
    print(
        f"[cycle] held (opposed grasp under the current gate) on {100 * hfrac:.1f}% of all steps,"
        f" {100 * float(held[gsteps].mean()) if gsteps.any() else 0.0:.1f}% of at-goal steps"
    )
    if dips:
        n = len(dips)
        print(
            f"[cycle] dips preceded by tilt past the gate: {sum(d['tilt_before'] for d in dips)}/{n};"
            f" by a broken grasp: {sum(d['grasp_break_before'] for d in dips)}/{n};"
            f" mug held through the dip (held frac >= 0.9): {sum(d['held_during_frac'] >= 0.9 for d in dips)}/{n}"
        )
        print(
            f"[cycle] depth median {sorted(d['depth_m'] for d in dips)[n // 2]:.3f} m, steps median {sorted(d['steps'] for d in dips)[n // 2]},"
            f" relifted: {sum(d['relift'] is not None for d in dips)}/{n}"
        )
        print("[cycle] per-term reward per step, at-goal steps vs during dips:")
        for i, t in enumerate(terms):
            g = float(at_goal_rew[i] / max(at_goal_steps, 1))
            d = sum(d["rew_during_per_step"][t] for d in dips) / n
            print(f"    {t:22s} at-goal {g:8.3f}   dip {d:8.3f}")
    if args_cli.out:
        with open(args_cli.out, "w") as f:
            json.dump(
                {
                    "terms": terms,
                    "episodes": episodes,
                    "reached": reached,
                    "dips": dips,
                    "z": z.tolist(),
                    "err": err.tolist(),
                    "up": up.tolist(),
                    "held": held.tolist(),
                    "done": done.tolist(),
                    "joint_names": joint_names,
                    "joint_pos": jpos.tolist(),
                    "fmin": fmin.tolist(),
                },
                f,
            )
        print(f"[cycle] wrote {args_cli.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
