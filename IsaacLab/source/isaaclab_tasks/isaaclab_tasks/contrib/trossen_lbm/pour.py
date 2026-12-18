# SPDX-License-Identifier: BSD-3-Clause
"""Transfer a loose kiwi between free Inomata mugs, then hang the source."""

import math

import torch

from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.configclass import configclass

from ..trossen_mug_lift import mdp
from ..trossen_mug_tree import standard_hang as hang
from ..trossen_mug_tree.assets import TREE_MASS_KG, TRI_TREE_MASS_KG
from ..trossen_mug_tree.trossen_sim2real_cfg import TrossenMugHangStdEnvCfg
from .common import TABLE, EpisodeTerm, axis, item, local, norm, pose, safe, sensor, setup, speed, touching

RIM = 0.09716
RECEIVER_XY = (-0.145, -0.155)


def pour_state(env):
    source, sq = pose(env, "object")
    dest, dq = pose(env, "receiver")
    fruit, fq = pose(env, "kiwi")
    up = axis(sq)
    lip = source + RIM * up
    mouth = dest + RIM * axis(dq)
    return up, lip, mouth, local(env, "object", fruit), local(env, "receiver", fruit)


def pour_obs(env):
    up, lip, mouth, in_src, in_dst = pour_state(env)
    kiwi = env.scene["kiwi"].data
    return safe(
        torch.cat(
            (
                up,
                (mouth - lip).clamp(-0.6, 0.6),
                axis(pose(env, "receiver")[1]),
                in_src.clamp(-0.25, 0.25),
                in_dst.clamp(-0.25, 0.25),
                axis(kiwi.root_quat_w.torch),
                kiwi.root_lin_vel_w.torch.clamp(-1.5, 1.5),
            ),
            dim=1,
        )
    )


def rim_passage(previous, current, outward):
    """Interpolate a crossing in the moving mug frame even if it spans a control tick."""
    z0, z1 = previous[:, 2], current[:, 2]
    crossed = ((z0 < RIM) & (z1 >= RIM)) if outward else ((z0 >= RIM) & (z1 < RIM))
    t = (RIM - z0) / torch.where(crossed, z1 - z0, 1.0)
    xy = torch.lerp(previous[:, :2], current[:, :2], t[:, None])
    return crossed & (norm(xy) < 0.030)


class PourLift(EpisodeTerm):
    """Only a retained transfer unlocks the existing branch-entry and release rewards."""

    names = (
        "loaded_lift",
        "raised_over_target",
        "tilt_70",
        "pour_exit",
        "rim_entry",
        "catch",
        "kiwi_retained",
        "receiver_tipped",
        "kiwi_on_table",
        "max_tilt_deg",
        "closest_pour_m",
    )

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.current = self.buffer("post_pour_lift")
        self.ready = self.buffer("ready", torch.bool)

    def __call__(self, env):
        up, lip, mouth, src, dst = pour_state(env)
        receiver, rq = pose(env, "receiver")
        upright = axis(rq)[:, 2]
        held = env.reward_manager.get_term_cfg("grasp").func.current > 0.5
        lift = (hang.mug_clearance(env) / 0.04).clamp(0.0, 1.0) * held
        tilt = torch.acos(up[:, 2].clamp(-1.0, 1.0))
        lifted = (lift >= 1) & ~env.reset_terminated
        # A valid exit starts with a loaded pickup. The fruit cannot be swept off
        # the table, poked into the receiver or transferred by throwing the mug.
        inside = (src[:, 2] > 0.015) & (src[:, 2] < RIM) & (norm(src[:, :2]) < 0.023)
        loaded = self.latch("loaded", lifted & inside)
        spilled = self.latch("spilled", pose(env, "kiwi")[0][:, 2] - env.scene.env_origins[:, 2] < TABLE + 0.035)
        tipped = self.latch("tipped", upright < 0.50)
        valid = ~spilled & ~tipped & ~env.reset_terminated
        old_src = self.buffer("src", width=3)
        old_dst = self.buffer("dst", width=3)
        out = rim_passage(old_src, src, True) & loaded & held & (tilt > 1.1)
        exited = self.latch("exit", out & valid)
        entered = self.latch("entry", exited & rim_passage(old_dst, dst, False) & valid)
        old_src.copy_(src)
        old_dst.copy_(dst)
        # The bound on the centre keeps the entire fruit under the lip, even
        # with its 33.3 mm long semi-axis vertical.
        seated = (dst[:, 2] > 0.018) & (dst[:, 2] < RIM - 0.0333) & (norm(dst[:, :2]) < 0.017)
        standing = (upright > 0.97) & ((receiver[:, 2] - env.scene.env_origins[:, 2] - TABLE).abs() < 0.008)
        calm = (speed(env, "receiver") < 0.05) & (speed(env, "kiwi") < 0.08)
        retained = valid & entered & seated & standing & calm & touching(env, "fruit_receiver")
        count = self.consecutive("settled", retained)
        caught = self.latch("caught", count >= 9)
        self.ready[:] = caught & valid & seated & standing
        self.current[:] = self.ready * lift

        # Stay above the moving opening. Reward closing the horizontal miss,
        # gaining rim clearance and rotating the source into a pouring attitude.
        # Any azimuth and any grip are admissible. No robot pose or clock target.
        delta = lip - mouth
        lateral = norm(delta[:, :2] + 0.03 * up[:, :2])
        gap = delta[:, 2]
        height = (0.075 - gap).clamp_min(0) + (gap - 0.145).clamp_min(0)
        miss = torch.hypot(lateral, height)
        closeness = torch.exp(-miss / 0.18)
        precise = torch.exp(-miss / 0.045)
        rotation = (tilt / 1.92).clamp_max(1.0)
        carrying = lifted & inside & ~exited & valid
        high = self.latch("high", carrying & (gap > 0.045) & (lateral < 0.065))
        tilted = self.latch("tilted", carrying & (tilt > math.radians(70)))
        score = 36 * closeness + 18 * precise + 46 * rotation * (0.25 + 0.75 * closeness)
        credit = lift * (10 + score) * valid * inside
        # The transferred kiwi replaces the need to support the payload. Keep the
        # approach credit until the fate of an airborne fruit is known.
        last = self.buffer("carry")
        flight = exited & ~caught & valid & (pose(env, "kiwi")[0][:, 2] > receiver[:, 2])
        credit = torch.where(flight, last, credit)
        credit = torch.where(caught & valid, 110.0, credit)
        gain = credit - last
        last.copy_(credit)
        progress = self.peak("raise", lift)
        gain += 5.0 * progress + 0.35 * self.peak("align", score * carrying)
        gain += 20.0 * self.peak("pass", entered.float()) + 25.0 * self.peak("settle", (count / 9).clamp_max(1))
        gain += 85.0 * self.peak("catch", caught.float())
        self.peak("tilt", tilt * carrying)
        self.peak("close", (0.5 - miss).clamp_min(0) * carrying)
        self.record(
            loaded,
            high,
            tilted,
            exited,
            entered,
            caught,
            self.ready,
            tipped,
            spilled,
            self.best["tilt"].rad2deg(),
            0.5 - self.best["close"],
        )
        return safe(gain) / env.step_dt


class PostPourEntry(hang.thread_discovery):
    """Withdraw support if the kiwi comes out of the receiver after threading."""

    def __call__(self, env, tree_limits, geometry):
        reward = super().__call__(env, tree_limits=tree_limits, **geometry)
        ready = env.reward_manager.get_term_cfg("lifted").func.ready
        self.engaged &= ready
        self._armed &= ready
        self.support *= ready
        self.depth_m *= ready
        return reward


@configclass
class PourHangEnvCfg(TrossenMugHangStdEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        if not self._policy_from_home():
            raise ValueError("PourHang requires discovery from home")
        setup(self, 32.0, eye=(-0.35, -0.68, 0.67), lookat=(0.015, -0.095, 0.145))
        self.scene.receiver = item(
            self.scene.object, "Receiver", "mug", (*RECEIVER_XY, TABLE + 0.001), (0.0, 0.0, 2**-0.5, 2**-0.5)
        )
        sx, sy, sz = self.scene.object.init_state.pos
        self.scene.kiwi = item(self.scene.object, "Kiwi", "kiwi", (sx, sy, sz + 0.050), (0.0, 0.0, 2**-0.5, 2**-0.5))
        self.scene.fruit_receiver = sensor("Kiwi", "Receiver")
        # The rig tree USD has unit mass. Always scale from it to the TRI mass.
        ratio = TRI_TREE_MASS_KG / TREE_MASS_KG
        self.events.tree_mass = EventTermCfg(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("tree", body_names=".*"),
                "operation": "scale",
                "mass_distribution_params": (ratio, ratio),
            },
        )
        self.observations.policy.pour = ObservationTermCfg(func=pour_obs)
        self.rewards.lifted = RewardTermCfg(func=PourLift, weight=1.0)
        params = dict(self.rewards.progress.params)
        self.rewards.progress = RewardTermCfg(
            func=PostPourEntry, weight=1.0, params={"tree_limits": params.pop("tree_limits"), "geometry": params}
        )


@configclass
class PourHangEnvCfgPlay(PourHangEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
