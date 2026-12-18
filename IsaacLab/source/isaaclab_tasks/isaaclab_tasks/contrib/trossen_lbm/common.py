# SPDX-License-Identifier: BSD-3-Clause
"""Shared fixture, observations and metrics. No policy actions are generated here."""

import os
from pathlib import Path

import torch
from isaaclab_newton.sensors import ContactSensorCfg

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg, ManagerTermBase
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from ..trossen_mug_lift import mdp
from ..trossen_mug_slide.trossen_sim2real_cfg import apply_dev_video_camera
from ..trossen_mug_tree.agents.rsl_rl_ppo_cfg import TrossenMugHangStdPPORunnerCfg
from . import oxo

ASSETS = Path(__file__).resolve().parent / "assets"
TABLE = 0.020
IDENTITY = (0.0, 0.0, 0.0, 1.0)
FRICTION = {
    "apple": 0.5,
    "kiwi": 0.5,
    "board": oxo.FRICTION,
    "blue_bin": 0.3,
    "red_bin": 0.3,
    "fork": 0.15,
    "spoon": 0.15,
}


@configclass
class LbmRunnerCfg(TrossenMugHangStdPPORunnerCfg):
    experiment_name = "trossen_lbm"
    save_interval = 50
    max_iterations = 2400
    check_for_nan = True


@configclass
class HomeEvents:
    """Exactly the default pose of every rigid body and the measured rig home."""

    reset_all = EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")


def video_colors(env, env_ids):
    """Copy USD colors onto Newton's generated visual copies for the recording.

    The convex hull importer gives each copy a different palette color. Only
    the viewer buffer is changed. Collision geometry and materials stay intact.
    """
    from isaaclab_newton.physics import NewtonManager

    model = NewtonManager.get_model()
    colors = model.shape_color.numpy().copy()
    visible = {label: i for i, label in enumerate(model.shape_label) if "/env_0/" in label}
    for label, i in visible.items():
        if "/MugTree/" in label:
            colors[i] = (0.55, 0.34, 0.19)
        elif "/Cup/" in label or "/Receiver/" in label or ("/Object/" in label and "tree" in env.scene.rigid_objects):
            colors[i] = (0.84, 0.86, 0.90)
        elif "/collisions_" in label and label.endswith("_visual"):
            colors[i] = colors[visible.get(label.removesuffix("_visual"), i)]
    model.shape_color.assign(colors)


def setup(cfg, seconds, eye, lookat):
    if not cfg.actions.arm_action.cmd_brake or not cfg.actions.gripper_action.binary:
        raise ValueError("Source scripts/experiments/trossen_rig_profile.sh with S2R_RIG_PROFILE=slow")
    if os.environ.get("S2R_ACTOR_OBS"):
        raise ValueError("These tasks use scene state. Unset S2R_ACTOR_OBS.")
    cfg.episode_length_s = seconds
    cfg.commands.object_pose.resampling_time_range = (seconds + 1, seconds + 1)
    cfg.observations.policy.enable_corruption = False
    cfg.observations.policy.history_length = 3
    cfg.events = HomeEvents()
    cfg.curriculum = None
    # Keep the plant delay representable at every resolution.
    k = int(os.getenv("LBM_SUBSTEPS", "15"))
    if k <= 0 or k % 3:
        raise ValueError("LBM_SUBSTEPS must be a positive multiple of 3 (1/90 s command delay)")
    cfg.sim.dt = 1 / (30 * k)
    cfg.decimation = cfg.sim.render_interval = k
    apply_dev_video_camera(cfg, eye=eye, lookat=lookat)
    if os.getenv("S2R_DEV_VIDEO") == "1":
        cfg.events.video_colors = EventTermCfg(func=video_colors, mode="startup")


def item(template, path, name, pos, rot=IDENTITY):
    """Use the rig's convex contact settings and the individual TRI material."""
    obj = template.copy()
    obj.prim_path = "{ENV_REGEX_NS}/" + path
    obj.init_state = RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot)
    if name != "mug":
        obj.spawn.usd_path = str(ASSETS / f"{name}.usda")
        mat = obj.spawn.physics_material
        mat.static_friction = mat.dynamic_friction = FRICTION[name]
    return obj


def sensor(body, target):
    return ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/" + body,
        filter_shape_prim_expr=["{ENV_REGEX_NS}/" + target + "/collisions_.*/.*"],
    )


def touching(env, name, threshold=0.01):
    # Norm per shape avoids cancellation when an object is wedged between two walls.
    f = env.scene.sensors[name].data.force_matrix_w.torch
    return (f.square().sum(dim=-1) > threshold**2).any(dim=(1, 2))


def pose(env, name):
    obj = env.scene[name].data
    return obj.root_pos_w.torch, obj.root_quat_w.torch


def local(env, name, point):
    pos, rot = pose(env, name)
    return quat_apply_inverse(rot, point - pos)


def axis(rot, dim=2):
    unit = torch.zeros_like(rot[:, :3])
    unit[:, dim] = 1
    return quat_apply(rot, unit)


def speed(env, name):
    return torch.linalg.vector_norm(env.scene[name].data.root_lin_vel_w.torch, dim=1)


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def safe(x):
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


class EpisodeTerm(ManagerTermBase):
    """Best progress per world and the last completed episode of each world.

    A metric samples the final control step unless its caller explicitly latches it.
    Capture before auto-reset so state from the next episode never counts.
    """

    names = ()

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sample = torch.zeros(env.num_envs, len(self.names) + 1, device=env.device)
        self.finished = torch.zeros_like(self.sample)
        self.best = {}
        self.state = {}

    def buffer(self, name, dtype=torch.float32, width=None):
        if name not in self.state:
            shape = (self.num_envs,) if width is None else (self.num_envs, width)
            self.state[name] = torch.zeros(shape, device=self.device, dtype=dtype)
        return self.state[name]

    def peak(self, name, value):
        value = safe(value)
        if name not in self.best:
            self.best[name] = torch.zeros_like(value)
        gain = (value - self.best[name]).clamp_min(0.0)
        self.best[name] += gain
        return gain

    def latch(self, name, value):
        ever = self.buffer(name, torch.bool)
        ever |= value
        return ever

    def consecutive(self, name, condition):
        count = self.buffer(name, torch.long)
        count[:] = torch.where(condition, count + 1, 0)
        return count

    def record(self, *values):
        self.sample[:, 0] = 1
        self.sample[:, 1:] = torch.stack(values, dim=1)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.finished[ids] = self.sample[ids]
        stats = self.finished.sum(dim=0)
        log = self._env.extras.setdefault("log", {})
        for name, value in zip(self.names, (stats[1:] / stats[0].clamp_min(1)).tolist(), strict=True):
            log[f"Metrics/{name}"] = value
        self.sample[ids] = 0
        for tensor in (*self.state.values(), *self.best.values()):
            tensor[ids] = 0
