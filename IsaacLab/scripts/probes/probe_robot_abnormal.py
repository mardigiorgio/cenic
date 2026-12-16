# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Root-cause probe for ``robot_abnormal`` terminations of a vision student.

``robot_abnormal`` fires when any joint velocity exceeds 25 rad/s or the state goes
non-finite; the arm's velocity caps are 2-3 rad/s, so only a contact impulse through a
low-inertia joint can produce it. This rolls a student out in its own training world
(Kit, cameras, full DR) and, for every trip, records the joint that tripped, its
velocity, the finger-table and finger-mug contact forces over the preceding steps, the
phase (mug moved or not), the raw action magnitude, and the env's delay, lag and gain
draws; then prints the breakdown against the envs that did not trip.

  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_robot_abnormal.py \\
      --load_run <vision distill run> --checkpoint model_100.pt --num_envs 64 --episodes 2
"""

# ruff: noqa: E501 -- the report lines are long on purpose (one fact per line)
from __future__ import annotations

import argparse
import os
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-Slide-Mug-Trossen-DistillVision-v0")
parser.add_argument("--load_run", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--episodes", type=int, default=2)
parser.add_argument("--seed", type=int, default=17)
parser.add_argument("--stochastic", action="store_true", help="sample the student like the distillation rollout does")
args_cli, extra = parser.parse_known_args()
os.environ.setdefault("TROSSEN_RAILS", "1")
if "physics=newton" not in extra:
    extra.append("physics=newton")
sys.argv = [sys.argv[0]] + extra

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_newton.sensors import ContactSensorCfg as NewtonContactSensorCfg  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    filter_unsupported_rsl_rl_kwargs,
    load_rsl_rl_checkpoint,
)

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import resolve_task_config  # noqa: E402
from isaaclab_tasks.utils.physics_presets import apply_solver_choice  # noqa: E402

VELOCITY_CAPS = {"left_shoulder": 2.0, "left_wrist_pitch": 3.0, "left_wrist_distal": 3.0}
LOOKBACK = 4


def fmt(x) -> str:
    return f"{float(x):.2f}"


def main() -> int:
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    apply_solver_choice(env_cfg, args_cli.solver)
    env_cfg.sim.dt, env_cfg.decimation, env_cfg.sim.render_interval = 1.0 / 90.0, 3, 3
    for name, cap in VELOCITY_CAPS.items():
        env_cfg.scene.robot.actuators[name].velocity_limit_sim = cap
    env_cfg.scene.finger_table_contact = NewtonContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/follower_left_gripper_.*",
        filter_shape_prim_expr=["{ENV_REGEX_NS}/Robot/tabletop_link/.*"],
    )
    env_cfg.scene.finger_mug_contact = NewtonContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/follower_left_gripper_.*",
        filter_shape_prim_expr=["{ENV_REGEX_NS}/Object/collisions_.*/.*"],
    )
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    kwargs = filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict())
    runner_cls = DistillationRunner if agent_cfg.class_name == "DistillationRunner" else OnPolicyRunner
    runner = runner_cls(env, kwargs, log_dir=None, device=agent_cfg.device)
    load_rsl_rl_checkpoint(
        runner, os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, args_cli.load_run, args_cli.checkpoint)
    )
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    if args_cli.stochastic:
        student = runner.alg.student
        student.eval()
        policy = lambda o: student(o, stochastic_output=True)  # noqa: E731 -- the distillation rollout

    u = env.unwrapped
    robot, obj = u.scene["robot"], u.scene["object"]
    tm = u.termination_manager
    names = list(tm._term_names)
    i_abn = names.index("robot_abnormal")
    arm_term = u.action_manager.get_term("arm_action")
    N, T = u.num_envs, int(u.max_episode_length)
    jn = robot.joint_names
    dev = u.device

    # The env resets a tripped env inside step(), so the post-step state is the reset
    # state: wrap the termination function itself to capture the joint velocities the
    # moment it fires.
    tripped_vel = {"q": None, "pos": None, "mask": None}
    lim = robot.data.joint_pos_limits.torch if hasattr(robot.data, "joint_pos_limits") else None
    lim = lim[0] if lim is not None else None  # (J, 2)
    cfg_abn = tm._term_cfgs[i_abn]
    inner = cfg_abn.func

    def capturing(env_, **kw):
        out = inner(env_, **kw)
        tripped_vel["q"] = robot.data.joint_vel.torch.clone()
        tripped_vel["pos"] = robot.data.joint_pos.torch.clone()
        tripped_vel["mask"] = out.clone()
        return out

    cfg_abn.func = capturing

    def force(sensor):
        f = u.scene[sensor].data.net_forces_w
        f = f.torch if hasattr(f, "torch") else f
        return torch.linalg.vector_norm(f, dim=-1).max(dim=1).values

    hist_ft = torch.zeros(LOOKBACK, N, device=dev)
    hist_fm = torch.zeros(LOOKBACK, N, device=dev)
    hist_a = torch.zeros(LOOKBACK, N, device=dev)
    hist_g = torch.zeros(LOOKBACK, N, device=dev)
    trips, clean = [], []
    ep_step = torch.zeros(N, dtype=torch.long, device=dev)
    mug0 = (obj.data.root_pos_w.torch[:, :2] - u.scene.env_origins[:, :2]).clone()
    obs = env.get_observations()
    with torch.inference_mode():
        for step in range(T * args_cli.episodes):
            if step % 300 == 0 and step > 0:
                print(
                    f"[abn] running: step {step}, robot_abnormal {len(trips)} of {len(trips) + len(clean)} episodes",
                    flush=True,
                )
            a = policy(obs)
            amax = a.abs().amax(dim=1)
            gmax = a[:, 6:8].abs().amax(dim=1) if a.shape[1] >= 8 else amax
            delay = arm_term._delay.clone() if hasattr(arm_term, "_delay") else torch.zeros(N, device=dev)
            beta = arm_term._beta[:, 0].clone() if hasattr(arm_term, "_beta") else torch.ones(N, device=dev)
            act = robot.actuators["left_shoulder"]
            kp = (
                act.stiffness[:, 0].clone()
                if torch.is_tensor(getattr(act, "stiffness", None))
                else torch.zeros(N, device=dev)
            )
            obs, _, dones, _ = env.step(a)
            ep_step += 1
            qvel = tripped_vel["q"] if tripped_vel["q"] is not None else robot.data.joint_vel.torch
            vmax, jmax = qvel.abs().max(dim=1)
            ft, fm = force("finger_table_contact"), force("finger_mug_contact")
            mug_env = obj.data.root_pos_w.torch[:, :2] - u.scene.env_origins[:, :2]
            moved = (mug_env - mug0).norm(dim=1) > 0.02
            delivered = mug_env[:, 0] > 0.26
            stage = getattr(u, "_slide_fsm_stage", torch.zeros(N, dtype=torch.long, device=dev))
            hist_ft = torch.cat([hist_ft[1:], ft[None]])
            hist_fm = torch.cat([hist_fm[1:], fm[None]])
            hist_a = torch.cat([hist_a[1:], amax[None]])
            hist_g = torch.cat([hist_g[1:], gmax[None]])
            d = tm._term_dones
            for i in torch.nonzero(dones > 0).flatten().tolist():
                rec = {
                    "abn": bool(d[i, i_abn]),
                    "step": int(ep_step[i]),
                    "joint": jn[int(jmax[i])],
                    "vmax": float(vmax[i]),
                    "ft_max4": float(hist_ft[:, i].max()),
                    "fm_max4": float(hist_fm[:, i].max()),
                    "a_max4": float(hist_a[:, i].max()),
                    "g_max4": float(hist_g[:, i].max()),
                    "carriage_pos": [float(x) for x in tripped_vel["pos"][i, -2:]]
                    if tripped_vel["pos"] is not None
                    else [],
                    "moved": bool(moved[i]),
                    "delivered": bool(delivered[i]),
                    "stage": int(stage[i]),
                    "delay": int(delay[i]),
                    "beta": float(beta[i]),
                    "kp": float(kp[i]),
                    "finite": bool(torch.isfinite(qvel[i]).all()),
                    "at_limit": (
                        float(
                            torch.minimum(
                                (tripped_vel["pos"][i] - lim[:, 0]).abs(), (lim[:, 1] - tripped_vel["pos"][i]).abs()
                            )[int(jmax[i])]
                        )
                        if lim is not None and tripped_vel["pos"] is not None
                        else float("nan")
                    ),
                }
                (trips if rec["abn"] else clean).append(rec)
            mug0[dones > 0] = (obj.data.root_pos_w.torch[:, :2] - u.scene.env_origins[:, :2])[dones > 0]
            ep_step[dones > 0] = 0
    n_all = len(trips) + len(clean)
    pct = 100 * len(trips) / max(n_all, 1)
    print(
        f"[abn] {args_cli.load_run} {args_cli.checkpoint}: {len(trips)} robot_abnormal of {n_all} episodes ({pct:.0f} %)"
    )
    if trips:
        from collections import Counter

        jc = Counter(t["joint"] for t in trips)
        print(f"[abn] tripping joint: {dict(jc.most_common(6))}")
        print(f"[abn] non-finite state at trip: {sum(not t['finite'] for t in trips)}/{len(trips)}")
        print(
            f"[abn] trip step: median {sorted(t['step'] for t in trips)[len(trips) // 2]}, before mug moved: {sum(not t['moved'] for t in trips)}/{len(trips)}"
        )
        print(f"[abn] max joint vel at trip: median {fmt(sorted(t['vmax'] for t in trips)[len(trips) // 2])} rad/s")
        gm = sorted(t["g_max4"] for t in trips)
        print(
            f"[abn] raw |gripper action| max in the 4 steps before: median {fmt(gm[len(gm) // 2])}, >= 6 in {sum(x >= 5.99 for x in gm)}/{len(gm)}; carriage positions at trip e.g. {[round(x, 3) for x in trips[0]['carriage_pos']]}"
        )
        lims = sorted(t["at_limit"] for t in trips)
        print(
            f"[abn] tripping joint's distance to its position limit at trip: median {fmt(lims[len(lims) // 2])} rad, within 0.05 rad in {sum(x < 0.05 for x in lims)}/{len(lims)}"
        )
        n_del = sum(t["delivered"] for t in trips)
        n_ret = sum(t["stage"] == 1 for t in trips)
        print(f"[abn] at trip: mug delivered {n_del}/{len(trips)}, stage 1 (retreat) {n_ret}/{len(trips)}")
        print(
            f"[abn] finger-table force in the 4 steps before: > 10 N in {sum(t['ft_max4'] > 10 for t in trips)}/{len(trips)}, > 100 N in {sum(t['ft_max4'] > 100 for t in trips)}/{len(trips)}; median {fmt(sorted(t['ft_max4'] for t in trips)[len(trips) // 2])} N"
        )
        print(
            f"[abn] finger-mug force in the 4 steps before: > 10 N in {sum(t['fm_max4'] > 10 for t in trips)}/{len(trips)}, > 100 N in {sum(t['fm_max4'] > 100 for t in trips)}/{len(trips)}; median {fmt(sorted(t['fm_max4'] for t in trips)[len(trips) // 2])} N"
        )
        print(
            f"[abn] raw |action| max in the 4 steps before: median {fmt(sorted(t['a_max4'] for t in trips)[len(trips) // 2])}, at the 6.0 clip in {sum(t['a_max4'] >= 5.99 for t in trips)}/{len(trips)}"
        )
        dc = Counter(t["delay"] for t in trips)
        dcl = Counter(t["delay"] for t in clean)
        print(f"[abn] delay draw among trips {dict(dc)} vs clean {dict(dcl)}")
        print(
            f"[abn] lag beta among trips: median {fmt(sorted(t['beta'] for t in trips)[len(trips) // 2])} vs clean {fmt(sorted(t['beta'] for t in clean)[len(clean) // 2]) if clean else 'nan'}; kp scale trips median {fmt(sorted(t['kp'] for t in trips)[len(trips) // 2])} vs clean {fmt(sorted(t['kp'] for t in clean)[len(clean) // 2]) if clean else 'nan'}"
        )
    if clean:
        print(
            f"[abn] clean episodes: finger-table force in their last 4 steps > 10 N in {sum(t['ft_max4'] > 10 for t in clean)}/{len(clean)}; raw |action| median {fmt(sorted(t['a_max4'] for t in clean)[len(clean) // 2])}"
        )
    env.close()
    return 0


if __name__ == "__main__":
    rc = main()
    simulation_app.close()
    raise SystemExit(rc)
