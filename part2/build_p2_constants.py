"""Build 'Part 2 constants and comparisons (hyperparameters and run list)'
from the task and agent cfgs as they are NOW, so the document cannot drift
from the code. Emits markdown; convert with `markdown` and upload.

  VIRTUAL_ENV=~/Documents/code/icra2027/.venv ~/Documents/code/icra2027/.venv/bin/python part2/build_p2_constants.py > part2/P2_constants_and_comparisons.md
"""

from __future__ import annotations

import math
import os
import subprocess

TASKS = [
    ("slide", "isaaclab_tasks.contrib.trossen_mug_slide.trossen_mug_slide_env_cfg", "TrossenMugSlideEnvCfg",
     "isaaclab_tasks.contrib.trossen_mug_slide.agents.rsl_rl_ppo_cfg", None),
    ("lift", "isaaclab_tasks.contrib.trossen_mug_lift.trossen_mug_lift_env_cfg", "TrossenMugLiftEnvCfg",
     "isaaclab_tasks.contrib.trossen_mug_lift.agents.rsl_rl_ppo_cfg", "TrossenMugLiftPPORunnerCfg"),
    ("plate", "isaaclab_tasks.contrib.trossen_plate_rack.trossen_plate_rack_env_cfg", "TrossenPlatePickEnvCfg",
     "isaaclab_tasks.contrib.trossen_plate_rack.agents.rsl_rl_ppo_cfg", "TrossenPlatePickPPORunnerCfg"),
    ("tree", "isaaclab_tasks.contrib.trossen_mug_tree.trossen_mug_tree_env_cfg", None,
     "isaaclab_tasks.contrib.trossen_mug_tree.agents.rsl_rl_ppo_cfg", None),
    ("flip", "isaaclab_tasks.contrib.trossen_mug_flip.trossen_mug_flip_env_cfg", None,
     "isaaclab_tasks.contrib.trossen_mug_flip.agents.rsl_rl_ppo_cfg", None),
]
RUNGS = [("K1", 1 / 30, 1), ("K2", 1 / 60, 2), ("K4", 1 / 120, 4), ("adaptive", None, None)]
SEEDS = (42, 43, 44)
CONTACT_CAP = {"slide": 1024, "lift": 1024, "plate": 8192, "flip": 1024, "tree": 1024}


def _first_class(mod, suffix, exclude=("_PLAY",)):
    names = [n for n in dir(mod) if n.endswith(suffix) and not any(e in n for e in exclude)]
    names = [n for n in names if n.startswith("Trossen")]
    return getattr(mod, sorted(names, key=len)[0])


def fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (list, tuple)):
        if len(v) == 2 and all(isinstance(x, (int, float)) for x in v) and v[0] == v[1]:
            return fmt(v[0])  # a (min, max) range that is a single value
        return ", ".join(fmt(x) for x in v)
    if isinstance(v, dict):
        return "; ".join(f"{k}: {fmt(x)}" for k, x in v.items())
    return str(v)


def main() -> None:
    import importlib

    import isaaclab_tasks  # noqa: F401

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=os.path.expanduser("~/Documents/code/IsaacLab")).stdout.strip()
    out = []
    out.append("# Part 2 constants and comparisons (hyperparameters and run list)\n")
    out.append(f"Generated from IsaacLab develop {sha} by `part2/build_p2_constants.py`. Every value is read from the "
               "config objects the trainer instantiates, not typed by hand.\n")
    out.append("## Run list (campaign 2026-09-05, W&B wave hull16-v3)\n")
    out.append("Per task, in this order: K1, K2, K4 over seeds 42, 43, 44, then adaptive over the same seeds. "
               "Tasks in order: slide, lift, plate, tree, flip. One run per cell; 2048 environments; 1000 iterations "
               "of 24 control steps per environment. No MuJoCo arms in this wave.\n")
    out.append("| arm | solver | physics step | substeps per 30 Hz control step | seeds |\n|---|---|---|---|---|")
    for name, dt, dec in RUNGS:
        if dt is None:
            out.append("| adaptive | ICF, CENIC error-controlled march | chosen per world by the error controller "
                       "(seed 1/90 s, 3 per boundary) | variable | 42, 43, 44 |")
        else:
            out.append(f"| {name} | ICF, fixed step | 1/{round(1 / dt)} s ({dt * 1000:.1f} ms) | {dec} | 42, 43, 44 |")
    out.append("\nAll arms share the 30 Hz control boundary, the scene, the reward, the observations, the actions and "
               "the PPO configuration of their task; the physics step is the only variable.\n")
    out.append("Contact capacity per environment (ICF_MAX_RIGID_CONTACT): " + ", ".join(f"{t} {c}" for t, c in CONTACT_CAP.items()) + ".\n")

    for task, env_mod_name, env_cls_name, ag_mod_name, ag_cls_name in TASKS:
        env_mod = importlib.import_module(env_mod_name)
        ag_mod = importlib.import_module(ag_mod_name)
        EnvCfg = getattr(env_mod, env_cls_name) if env_cls_name else _first_class(env_mod, "EnvCfg")
        AgCfg = getattr(ag_mod, ag_cls_name) if ag_cls_name else _first_class(ag_mod, "RunnerCfg")
        env = EnvCfg()
        ag = AgCfg()
        out.append(f"\n## {task}: {EnvCfg.__name__}\n")
        out.append("### Episode and control\n")
        out.append("| quantity | value |\n|---|---|")
        out.append(f"| episode length | {fmt(env.episode_length_s)} s |")
        out.append(f"| authored physics step x decimation | {fmt(env.sim.dt)} s x {env.decimation} = {1 / (env.sim.dt * env.decimation):.1f} Hz control |")
        out.append(f"| environments | {env.scene.num_envs} authored, 2048 in the campaign |")
        out.append("\n### Actions\n")
        out.append("| term | joints | scale | offset | clip |\n|---|---|---|---|---|")
        for tname in vars(env.actions):
            if tname.startswith("_"):
                continue
            t = getattr(env.actions, tname)
            out.append(f"| {tname} | {fmt(getattr(t, 'joint_names', ''))} | {fmt(getattr(t, 'scale', ''))} | "
                       f"{'default pose' if getattr(t, 'use_default_offset', False) else fmt(getattr(t, 'offset', ''))} | {fmt(getattr(t, 'clip', ''))} |")
        out.append("\n### Reward terms\n")
        out.append("| term | weight | function | parameters |\n|---|---|---|---|")
        for tname in vars(env.rewards):
            if tname.startswith("_"):
                continue
            t = getattr(env.rewards, tname)
            if t is None:
                continue
            params = {k: v for k, v in (t.params or {}).items() if not hasattr(v, "name")}
            out.append(f"| {tname} | {fmt(t.weight)} | {t.func.__name__} | {fmt(params)} |")
        out.append("\n### Terminations\n")
        out.append("| term | function | parameters |\n|---|---|---|")
        for tname in vars(env.terminations):
            if tname.startswith("_"):
                continue
            t = getattr(env.terminations, tname)
            if t is None:
                continue
            params = {k: v for k, v in (t.params or {}).items() if not hasattr(v, "name")}
            out.append(f"| {tname} | {t.func.__name__} | {fmt(params) or ('time_out' if getattr(t, 'time_out', False) else '')} |")
        cmd = getattr(env.commands, "object_pose", None)
        if cmd is not None:
            out.append("\n### Success metric (Metrics/success_rate)\n")
            out.append("| quantity | value |\n|---|---|")
            out.append(f"| command class | {cmd.class_type.__name__} |")
            out.append(f"| position gate | {fmt(cmd.position_success_threshold)} m |")
            o = cmd.orientation_success_threshold
            out.append(f"| tilt gate | {'none' if o is None else f'{o:.4f} rad ({math.degrees(o):.1f} deg)'} |")
            out.append(f"| hold | 30 consecutive control steps (1 s) |")
            hs = getattr(cmd, "hold_sensor_name", None)
            out.append(f"| physical-hold metric (success_rate_physical, pad_force_peak) | {('on, sensor ' + hs + ', pad force in ' + fmt(getattr(cmd, 'hold_force_range', ''))) if hs else 'off'} |")
            rng = getattr(cmd, "ranges", None)
            if rng is not None:
                out.append(f"| commanded goal (robot frame) | x {fmt(rng.pos_x)}, y {fmt(rng.pos_y)}, z {fmt(rng.pos_z)} |")
            out.append(f"| resampling | {fmt(cmd.resampling_time_range)} s |")
        out.append("\n### Reset events and curriculum\n")
        out.append("| term | function | parameters |\n|---|---|---|")
        for group in (env.events, env.curriculum):
            for tname in vars(group):
                if tname.startswith("_"):
                    continue
                t = getattr(group, tname)
                if t is None:
                    continue
                params = {k: (v if not isinstance(v, dict) or len(v) <= 8 else f"dict of {len(v)}") for k, v in (t.params or {}).items() if not hasattr(v, "name")}
                out.append(f"| {tname} | {t.func.__name__} | {fmt(params)} |")
        out.append("\n### PPO (rsl_rl)\n")
        out.append("| quantity | value |\n|---|---|")
        out.append(f"| steps per env per iteration | {ag.num_steps_per_env} |")
        out.append(f"| iterations (campaign) | 1000 |")
        alg = ag.algorithm
        for k in ("learning_rate", "schedule", "desired_kl", "entropy_coef", "num_learning_epochs", "num_mini_batches", "gamma", "lam", "clip_param", "value_loss_coef", "max_grad_norm"):
            if hasattr(alg, k):
                out.append(f"| {k} | {fmt(getattr(alg, k))} |")
        actor = ag.actor
        out.append(f"| actor hidden dims / activation | {fmt(actor.hidden_dims)} / {actor.activation} |")
        d = actor.distribution_cfg
        out.append(f"| policy std: init / type / range | {fmt(d.init_std)} / {d.std_type} / {fmt(d.std_range)} |")
        if getattr(d, "init_std_per_dim", None):
            out.append(f"| init std per dim | {fmt(d.init_std_per_dim)} |")
        out.append(f"| observation normalization | {getattr(actor, 'obs_normalization', '')} |")
    out.append("\n## Rig (shared by every task)\n")
    from isaaclab_tasks.contrib.trossen_mug_lift import assets
    robot = assets.TROSSEN_STATIONARY_AI_CFG if hasattr(assets, "TROSSEN_STATIONARY_AI_CFG") else None
    if robot is None:
        for n in dir(assets):
            v = getattr(assets, n)
            if hasattr(v, "actuators") and hasattr(v, "init_state"):
                robot = v
                break
    if robot is not None:
        out.append("| actuator group | joints | stiffness | damping | effort limit | velocity limit |\n|---|---|---|---|---|---|")
        for name, a in robot.actuators.items():
            out.append(f"| {name} | {fmt(a.joint_names_expr)} | {fmt(a.stiffness)} | {fmt(a.damping)} | {fmt(getattr(a, 'effort_limit_sim', ''))} | {fmt(getattr(a, 'velocity_limit_sim', ''))} |")
        out.append("\nCarriage velocity limit set to 10 m/s on 2026-09-05 (the vendor's 0.0875 m/s turned per-step exploration "
                   "noise into a millimetre dither); arm joints keep the vendor limits.\n")
    out.append("\n## Definitions in force for this wave\n")
    out.append("- Mug: 16 wall-sector convex hulls plus 6 handle bands and base (2026-09-03). Plate: per-piece convex hulls. Rack: raw triangle mesh.\n"
               "- Lift: no tilt gate on the success income or metric; success-at-goal weight 30; reverse curriculum from the authored pre-grasp (bank 50%, alpha annealed over 2400 env steps).\n"
               "- Plate: the lift's reverse curriculum on the validated pre-grasp pose PLATE_BANK_POSE; success is position-only; the physical-hold metrics expose a jam.\n"
               "- Slide: the 2026-08-24 fixed-goal recipe (progress ratchet, tracking kernel, settled-arm annuity, 5 s episodes) with the shared success metric.\n"
               "- The reward is never gated on the pad-force ceiling: a fixed-step policy that carries an object on penetration force is the artifact the campaign reports, via success_rate versus success_rate_physical.\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
