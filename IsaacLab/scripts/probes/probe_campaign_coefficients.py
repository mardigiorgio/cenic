# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Campaign coefficient audit: print every experiment-relevant coefficient of
the four campaign tasks and ASSERT the cross-task invariants that make the
adaptive-vs-fixed comparison airtight.

Pure config instantiation - no simulator, no GPU. Run it before every
campaign launch; a failed assertion is a broken invariant, not a style issue.

USAGE (single line, from the IsaacLab root)
  ~/Documents/code/icra2027/.venv/bin/python scripts/probes/probe_campaign_coefficients.py
"""

from __future__ import annotations

import math

# The K ladder (2026-09-05: {K1, K2, K3, K4} x 3 seeds, wall arm cut): every
# rung must preserve the 30 Hz control boundary. The tasks' authored
# default (1/90 x 3) is the adaptive arm's boundary seed, not a rung.
K_LADDER = {"K1": (1 / 30, 1), "K2": (1 / 60, 2), "K3": (1 / 90, 3), "K4": (1 / 120, 4)}
CONTROL_HZ = 30.0
SEED = 42
NUM_ENVS = 2048
CONTACT_CAP = {"slide": 1024, "lift": 1024, "flip": 1024, "plate": 8192, "tree": 1024}


def main() -> int:
    from isaaclab_tasks.contrib.trossen_mug_flip.agents.rsl_rl_ppo_cfg import TrossenMugFlipPPORunnerCfg
    from isaaclab_tasks.contrib.trossen_mug_flip.trossen_mug_flip_env_cfg import TrossenMugFlipEnvCfg
    from isaaclab_tasks.contrib.trossen_mug_lift import mdp as mdp_lift
    from isaaclab_tasks.contrib.trossen_mug_lift.agents.rsl_rl_ppo_cfg import TrossenMugLiftPPORunnerCfg
    from isaaclab_tasks.contrib.trossen_mug_lift.trossen_mug_lift_env_cfg import TrossenMugLiftEnvCfg
    from isaaclab_tasks.contrib.trossen_mug_slide.agents.rsl_rl_ppo_cfg import TrossenMugSlidePPORunnerCfg
    from isaaclab_tasks.contrib.trossen_mug_slide.trossen_mug_slide_env_cfg import TrossenMugSlideEnvCfg
    from isaaclab_tasks.contrib.trossen_mug_tree.agents.rsl_rl_ppo_cfg import TrossenMugHangPPORunnerCfg
    from isaaclab_tasks.contrib.trossen_mug_tree.trossen_mug_tree_env_cfg import TrossenMugHangEnvCfg
    from isaaclab_tasks.contrib.trossen_plate_rack.agents.rsl_rl_ppo_cfg import TrossenPlatePickPPORunnerCfg
    from isaaclab_tasks.contrib.trossen_plate_rack.trossen_plate_rack_env_cfg import TrossenPlatePickEnvCfg

    tasks = {
        "slide": (TrossenMugSlideEnvCfg(), TrossenMugSlidePPORunnerCfg()),
        "lift": (TrossenMugLiftEnvCfg(), TrossenMugLiftPPORunnerCfg()),
        "plate": (TrossenPlatePickEnvCfg(), TrossenPlatePickPPORunnerCfg()),
        "flip": (TrossenMugFlipEnvCfg(), TrossenMugFlipPPORunnerCfg()),
        "tree": (TrossenMugHangEnvCfg(), TrossenMugHangPPORunnerCfg()),
    }

    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    print(f"campaign constants: seed={SEED} num_envs={NUM_ENVS} contact caps={CONTACT_CAP}")
    print(
        f"K ladder: K1 dt=1/30 dec=1, K2 dt=1/60 dec=2, K3 dt=1/90 dec=3, K4 dt=1/120 dec=4; seeds 42/43/44; control {CONTROL_HZ} Hz throughout\n"
    )

    for name, (env, agent) in tasks.items():
        cmd = env.commands.object_pose
        dist = agent.actor.distribution_cfg
        control_dt = env.sim.dt * env.decimation
        print(f"=== {name} ===")
        print(
            f"  control: dt={env.sim.dt:.6f} x dec {env.decimation} = {1 / control_dt:.1f} Hz, episode {env.episode_length_s}s"
        )
        print(
            f"  actions: arm scale={env.actions.arm_action.scale}  gripper={type(env.actions.gripper_action).__name__}"
            + (f" scale={env.actions.gripper_action.scale}" if hasattr(env.actions.gripper_action, "scale") else "")
        )
        print(f"  explore: init_std={dist.init_std} range={dist.std_range}  entropy={agent.algorithm.entropy_coef}")
        tilt_str = "None" if cmd.orientation_success_threshold is None else round(cmd.orientation_success_threshold, 4)
        print(f"  success: {cmd.class_type.__name__} pos<{cmd.position_success_threshold} tilt<{tilt_str}")
        rew = {k: v.weight for k, v in vars(env.rewards).items() if hasattr(v, "weight")}
        print(f"  rewards: {rew}")
        events = [k for k in vars(env.events) if not k.startswith("_")]
        print(f"  events:  {events}\n")

        # ---- invariants ----
        check(abs(1 / control_dt - CONTROL_HZ) < 1e-6, f"{name}: control rate {1 / control_dt} != {CONTROL_HZ} Hz")
        for k, (dt, dec) in K_LADDER.items():
            if dt is not None:
                check(abs(dt * dec - 1 / CONTROL_HZ) < 1e-9, f"{name}: {k} override breaks the 30 Hz boundary")
        # Per-task success law (Marco, 2026-08-31): slide/lift keep the pose
        # gates; plate is orientation-free (lifting is the point); the FSM
        # tasks' success signal is the task_complete termination, so their
        # pose-based success tracking is OFF (both thresholds None) and the
        # success-rate channel is Episode_Termination/task_complete.
        if name in ("flip", "tree"):
            check(cmd.position_success_threshold is None, f"{name}: pose success tracking not disabled (pos)")
            check(cmd.orientation_success_threshold is None, f"{name}: pose success tracking not disabled (tilt)")
            check("task_complete" in vars(env.terminations), f"{name}: task_complete termination missing")
        else:
            check(cmd.position_success_threshold == 0.05, f"{name}: success pos gate != 0.05")
            # Success gates (Marco, 2026-09-05): lift and plate are judged on
            # arrival and hold with no tilt gate on metric or income. Both
            # ALSO log the physical-hold variant (success_rate_physical, pad
            # force inside the gripper's effort cap) so a jammed object shows
            # as the gap between the two rates; the reward is never gated on
            # it. Slide keeps its own recipe's gate.
            tilt_gate = {"plate": math.pi, "lift": None}.get(name, math.acos(0.87))
            if tilt_gate is None:
                check(cmd.orientation_success_threshold is None, f"{name}: success tilt gate should be None")
            else:
                check(
                    cmd.orientation_success_threshold is not None
                    and abs(cmd.orientation_success_threshold - tilt_gate) < 1e-6,
                    f"{name}: success tilt gate != {tilt_gate:.4f}",
                )
            if name in ("lift", "plate"):
                check(env.rewards.success.params.get("min_up_cos") == -1.0, f"{name}: success income still tilt-gated")
            hold = getattr(cmd, "hold_sensor_name", None)
            check(
                hold == ("pad_object_contact" if name in ("lift", "plate") else None),
                f"{name}: metric hold sensor = {hold}",
            )
            if name in ("lift", "plate"):
                lo, hi = cmd.hold_force_range
                check(
                    lo == 0.01 and hi == 400.0,
                    f"{name}: metric hold force range {cmd.hold_force_range} != (0.01, 400.0)",
                )
                check(mdp_lift.opposed_grasp.__defaults__[-1] == float("inf"), "reward grasp gate has a force ceiling")
        # Divergence fine: -50 in the direct economies; the staged FSM tasks
        # (flip 2026-08-29, tree) price it inside their potential scale.
        fine = {"flip": -8.0}.get(name, -50)
        check(env.rewards.early_termination.weight == fine, f"{name}: divergence fine != {fine}")
        check("physics_diverged" in vars(env.terminations), f"{name}: physics_diverged termination missing")
        dr = [k for k in events if "material" in k or "mass" in k or "com" in k or "nudge" in k]
        check(not dr, f"{name}: DR terms present in campaign cfg: {dr}")
        jitter = env.events.reset_object_position.params["pose_range"]
        check(all(v == (0.0, 0.0) for v in jitter.values()), f"{name}: object spawn jitter nonzero: {jitter}")

    # cross-task: the mug tasks share one tape-measured spawn spot
    sx, sy = tasks["slide"][0].scene.object.init_state.pos[:2]
    for t in ("lift", "flip"):
        check(tuple(tasks[t][0].scene.object.init_state.pos[:2]) == (sx, sy), f"{t}: mug spawn differs from slide")

    # Per-task recipes, by ruling (2026-08-27): the lift keeps its TESTED
    # pinch recipe ("lift literally works, we tested it"); wide-search
    # settings belong to the discovery tasks. Uniformity across tasks was
    # measured to BREAK the lift; these are the sanctioned values.
    WIDE_ARM = {
        "follower_left_joint_[0-2]": 0.5,
        "follower_left_joint_3": 1.0,
        "follower_left_joint_[4-5]": 1.5,
    }
    EXPECT = {
        "lift": {"std": (0.5, (0.05, 1.5)), "arm": 0.1, "grip": 0.05},
        "slide": {"std": (1.5, (0.05, 3.0)), "arm": WIDE_ARM, "grip": 0.15},
        "plate": {"std": (1.5, (0.05, 3.0)), "arm": WIDE_ARM, "grip": 0.15},
        # Flip re-recipe 2026-08-28/29 (measured): per-dim init_std, scalar
        # floor 0.05, zero entropy; the probe checks the scalar + range.
        "flip": {"std": (0.05, (0.05, 2.5)), "arm": WIDE_ARM, "grip": 0.15},
        # Tree (Marco-authored 2026-08-29): narrower wrist search than the
        # discovery trio, tight position gripper for the hang insert.
        "tree": {
            "std": (0.5, (0.05, 3.0)),
            "arm": {"follower_left_joint_[0-2]": 0.5, "follower_left_joint_[3-5]": 1.0},
            "grip": 0.05,
        },
    }
    for t, (env, agent) in tasks.items():
        exp = EXPECT[t]
        d = agent.actor.distribution_cfg
        check(
            d.init_std == exp["std"][0] and tuple(d.std_range) == exp["std"][1],
            f"{t}: exploration differs from its sanctioned recipe",
        )
        check(
            type(env.actions.gripper_action).__name__ == "JointPositionActionCfg",
            f"{t}: gripper is not position-controlled",
        )
        check(env.actions.gripper_action.scale == exp["grip"], f"{t}: gripper scale != {exp['grip']}")
        check(env.actions.arm_action.scale == exp["arm"], f"{t}: arm scale differs from its sanctioned recipe")

    # lift starts pinned: zero home scatter, exact bank poses
    lift_ev = tasks["lift"][0].events
    check(lift_ev.randomize_arm_start.params["position_range"] == (0.0, 0.0), "lift: home-start scatter nonzero")
    check(lift_ev.reset_arm_grasp_bank.params["noise"] == 0.0, "lift: grasp-bank noise nonzero")

    if failures:
        print("AUDIT FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("AUDIT PASSED: all invariants hold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
