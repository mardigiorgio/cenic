# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What kind of contact is a lift policy making with the mug: a clamp on the wall, or two fingers touching it?

The lift's income is gated on a grasp test. This probe reads that test two ways at every step, the contact
gate the campaign uses (every pad touches the mug) and the clamp gate (the mug is between the pads), together
with where the pads sit in the mug's own frame: their distance from the mug axis and their height above its
base. A pad closer to the axis than the rim radius and below the rim is inside the cup.

Three sources of actions:

  --checkpoint <model.pt>   the deterministic policy of a training run
  --scripted_close          every world starts at the banked pre-grasp and closes the gripper: a known clamp
  --random                  zero-mean Gaussian actions at the trainer's initial standard deviation: how often
                            exploration alone produces each kind of contact

The scripted close is the reference that the clamp gate must accept; a policy parked with both fingers in the
cup is the case it must reject while the contact gate accepts it.

    ./isaaclab.sh -p scripts/probes/probe_lift_grasp_type.py --scripted_close --solver icf-adaptive physics=newton
    ./isaaclab.sh -p scripts/probes/probe_lift_grasp_type.py --checkpoint <model.pt> --solver icf-adaptive physics=newton
"""

from __future__ import annotations

import argparse
import json
import sys

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", type=str, default="IsaacContrib-Lift-Mug-Trossen-Plant-v0")
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--scripted_close", action="store_true")
parser.add_argument("--random", action="store_true")
parser.add_argument("--close_cmd", type=float, default=-3.0, help="Gripper action of the scripted close.")
parser.add_argument("--bank_fraction", type=float, default=None, help="Override the share of banked pre-grasp starts.")
parser.add_argument("--solver", type=str, default="icf-adaptive")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--window", type=int, default=30, help="Final steps over which the end state is read.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument(
    "--noise_on",
    type=str,
    default="all",
    choices=["all", "arm", "gripper"],
    help="--random: action dims that get noise.",
)
parser.add_argument("--gripper_scale", type=float, default=None, help="Override the gripper action scale.")
parser.add_argument(
    "--gripper_goal_time", type=float, default=None, help="Override the gripper's firmware goal time [periods]."
)
parser.add_argument(
    "--bank_carriage", type=float, default=None, help="Override the banked pre-grasp's carriage opening [m]."
)
parser.add_argument(
    "--bank_gripper_offset",
    type=float,
    default=None,
    help="Gripper target a zero action commands on banked starts [m].",
)
parser.add_argument("--out", type=str, default="")

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

add_launcher_args(parser)
parser.set_defaults(visualizer=[])

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args
if sum([bool(args_cli.checkpoint), args_cli.scripted_close, args_cli.random]) != 1:
    parser.error("give exactly one of --checkpoint, --scripted_close, --random")


def main() -> int:
    import gymnasium as gym
    import torch

    from isaaclab.utils.math import subtract_frame_transforms

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, filter_unsupported_rsl_rl_kwargs

    from isaaclab_tasks.contrib.trossen_mug_lift import mdp
    from isaaclab_tasks.contrib.trossen_mug_lift.trossen_mug_lift_env_cfg import MUG_RIM_HEIGHT, MUG_RIM_RADIUS
    from isaaclab_tasks.utils.hydra import resolve_task_config
    from isaaclab_tasks.utils.physics_presets import apply_solver_choice

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")

    with launch_simulation(env_cfg, args_cli):
        n = args_cli.num_envs
        env_cfg.scene.num_envs = n
        apply_solver_choice(env_cfg, args_cli.solver)
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.curriculum = None
        bank = env_cfg.events.reset_arm_grasp_bank
        if args_cli.bank_fraction is not None:
            bank.params["bank_fraction"] = args_cli.bank_fraction
        elif args_cli.scripted_close or args_cli.random:
            bank.params["bank_fraction"] = 1.0
        if args_cli.gripper_scale is not None:
            env_cfg.actions.gripper_action.scale = args_cli.gripper_scale
        if args_cli.gripper_goal_time is not None:
            env_cfg.actions.gripper_action.goal_time_periods = (args_cli.gripper_goal_time, args_cli.gripper_goal_time)
        if args_cli.bank_carriage is not None:
            pose = dict(bank.params["pose"])
            for name in pose:
                if "carriage" in name:
                    pose[name] = args_cli.bank_carriage
            bank.params["pose"] = pose
        if args_cli.bank_gripper_offset is not None:
            bank.params["gripper_offset"] = args_cli.bank_gripper_offset
        env = gym.make(args_cli.task, cfg=env_cfg)
        u = env.unwrapped
        dev = u.device
        env_w = RslRlVecEnvWrapper(env)
        n_act = u.action_manager.total_action_dim
        n_arm = u.action_manager.get_term("arm_action").action_dim
        gen = torch.Generator(device=dev).manual_seed(args_cli.seed)
        if args_cli.checkpoint:
            from rsl_rl.runners import OnPolicyRunner

            runner = OnPolicyRunner(
                env_w, filter_unsupported_rsl_rl_kwargs(agent_cfg.to_dict()), log_dir=None, device=dev
            )
            runner.load(args_cli.checkpoint)
            policy = runner.get_inference_policy(device=dev)
        elif args_cli.scripted_close:

            def policy(_obs):
                act = torch.zeros(n, n_act, device=dev)
                act[:, n_arm:] = args_cli.close_cmd
                return act

        else:
            std = float(agent_cfg.actor.distribution_cfg.init_std)

            mask = torch.zeros(n_act, device=dev)
            if args_cli.noise_on in ("all", "arm"):
                mask[:n_arm] = 1.0
            if args_cli.noise_on in ("all", "gripper"):
                mask[n_arm:] = 1.0

            def policy(_obs):
                return torch.randn(n, n_act, device=dev, generator=gen) * std * mask

        robot = u.scene["robot"]
        obj = u.scene["object"]
        pad_ids = [robot.find_bodies(name)[0][0] for name in mdp._PAD_BODIES]
        car_ids, _ = robot.find_joints("follower_left_.*_carriage_joint")
        horizon = int(u.max_episode_length)
        z0 = None
        contact_steps = torch.zeros(n, device=dev)
        clamp_steps = torch.zeros(n, device=dev)
        clamp_run = torch.zeros(n, device=dev)
        clamp_run_best = torch.zeros(n, device=dev)
        end = {
            k: []
            for k in (
                "contact",
                "clamp",
                "r_left",
                "r_right",
                "z_left",
                "z_right",
                "r_mid",
                "carriage",
                "f_left",
                "f_right",
                "rise",
            )
        }
        obs, _ = env_w.reset()
        with torch.inference_mode():
            for k in range(horizon - 1):
                obs, _, _, _ = env_w.step(policy(obs))
                if z0 is None:
                    z0 = obj.data.root_pos_w.torch[:, 2].clone()
                contact = mdp.opposed_grasp(u, "pad_object_contact", 0.01)
                clamp = mdp.clamp_grasp(u, 0.01)
                contact_steps += contact.float()
                clamp_steps += clamp.float()
                clamp_run = torch.where(clamp, clamp_run + 1, torch.zeros_like(clamp_run))
                clamp_run_best = torch.maximum(clamp_run_best, clamp_run)
                if k >= horizon - 1 - args_cli.window:
                    pads_w = robot.data.body_pos_w.torch[:, pad_ids]
                    in_mug = []
                    for j in range(2):
                        p, _ = subtract_frame_transforms(
                            obj.data.root_pos_w.torch, obj.data.root_quat_w.torch, pads_w[:, j]
                        )
                        in_mug.append(p)
                    mid = 0.5 * (in_mug[0] + in_mug[1])
                    mags = mdp._pad_force_mags(u, "pad_object_contact")
                    end["contact"].append(contact.float())
                    end["clamp"].append(clamp.float())
                    end["r_left"].append(in_mug[0][:, :2].norm(dim=1))
                    end["r_right"].append(in_mug[1][:, :2].norm(dim=1))
                    end["z_left"].append(in_mug[0][:, 2])
                    end["z_right"].append(in_mug[1][:, 2])
                    end["r_mid"].append(mid[:, :2].norm(dim=1))
                    end["carriage"].append(robot.data.joint_pos.torch[:, car_ids].mean(dim=1))
                    end["f_left"].append(mags[:, 0])
                    end["f_right"].append(mags[:, 1] if mags.shape[1] > 1 else mags[:, 0])
                    end["rise"].append(obj.data.root_pos_w.torch[:, 2] - z0)
        e = {k: torch.stack(v, dim=0).mean(dim=0) for k, v in end.items()}  # per world, averaged over the window
        inside_l = (e["r_left"] < MUG_RIM_RADIUS) & (e["z_left"] < MUG_RIM_HEIGHT + 0.03)
        inside_r = (e["r_right"] < MUG_RIM_RADIUS) & (e["z_right"] < MUG_RIM_HEIGHT + 0.03)

        def med(x):
            return float(x.float().median())

        steps = horizon - 1
        res = {
            "task": args_cli.task,
            "source": args_cli.checkpoint or ("scripted close" if args_cli.scripted_close else "random actions"),
            "bank_fraction": float(bank.params["bank_fraction"]),
            "worlds": n,
            "end_contact_gate_worlds": int((e["contact"] > 0.5).sum()),
            "end_clamp_gate_worlds": int((e["clamp"] > 0.5).sum()),
            "end_both_pads_inside_cup_worlds": int((inside_l & inside_r).sum()),
            "end_one_pad_inside_worlds": int((inside_l ^ inside_r).sum()),
            "end_no_pad_inside_worlds": int((~inside_l & ~inside_r).sum()),
            "end_pad_axis_distance_m_median": [round(med(e["r_left"]), 4), round(med(e["r_right"]), 4)],
            "end_pad_height_above_base_m_median": [round(med(e["z_left"]), 4), round(med(e["z_right"]), 4)],
            "end_jaw_midpoint_axis_distance_m_median": round(med(e["r_mid"]), 4),
            "rim_radius_m": MUG_RIM_RADIUS,
            "rim_height_m": MUG_RIM_HEIGHT,
            "end_carriage_m_median": round(med(e["carriage"]), 4),
            "end_pad_force_N_median": [round(med(e["f_left"]), 2), round(med(e["f_right"]), 2)],
            "end_mug_rise_m_median": round(med(e["rise"]), 4),
            "contact_gate_share_of_steps": float(contact_steps.mean() / steps),
            "clamp_gate_share_of_steps": float(clamp_steps.mean() / steps),
            "worlds_with_5_consecutive_clamp_steps": int((clamp_run_best >= 5).sum()),
            "worlds_with_any_clamp_step": int((clamp_steps > 0).sum()),
        }
        for key, val in res.items():
            print(f"[grasp-type] {key}: {val}")
        if args_cli.out:
            with open(args_cli.out, "w") as f:
                json.dump(res, f, indent=1)
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
