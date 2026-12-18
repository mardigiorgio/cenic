# SPDX-License-Identifier: BSD-3-Clause
"""Transfer a loose kiwi between free Inomata mugs, then hang the source."""

import math

import torch
from isaaclab_newton.sensors import ContactSensorCfg

from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.configclass import configclass

from ..trossen_mug_lift import mdp, rig_pick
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


def upper_rim(env, rim_height, rim_radius):
    """Preserve annular approach credit, tapering off for deep intrusions."""
    value = hang.rim_alignment(env, rim_height, rim_radius)
    z = rig_pick.pad_positions(env)[:, :, 2].amin(dim=1)
    deep = (rim_height - 0.022 - z).clamp_min(0)
    return value * (0.35 + 0.65 * torch.exp(-deep / 0.014))


class RimProgress(hang.best_progress):
    _measures = {**hang.best_progress._measures, "reach": upper_rim}


def inner_clearance(pads):
    """The pad closest to the cup axis limits the space left for the kiwi."""
    radii = torch.linalg.vector_norm(pads[:, :, :2], dim=2)
    inner = torch.where((radii[:, 0] < radii[:, 1])[:, None], pads[:, 0], pads[:, 1])
    depth = RIM - inner[:, 2]
    # A few millimetres help the clamp hold. Beyond the lip the pad
    # obstructs progressively more of the bore, even at perfect aim.
    error = (depth - 0.014).clamp_min(0) + (0.006 - depth).clamp_min(0)
    return depth, torch.exp(-error / 0.017)


def pour_alignment(miss, tilt, outlet):
    """Support useful tilt over the receiver. A faraway inversion earns little."""
    closeness = torch.exp(-miss / 0.18)
    rotation = (tilt / math.radians(125)).clamp_max(1.0)
    invert = ((tilt - math.radians(75)) / math.radians(50)).clamp(0, 1)
    # Keep a broad approach signal for a new grasp. An inverted cup
    # with the fruit jammed against a finger is a poor way to pour.
    aim = (26 + 24 * rotation + 12 * invert) * closeness + 8 * torch.exp(-miss / 0.045)
    return aim + (52 * rotation + 60 * invert) * outlet * closeness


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
        "tilt_110",
        "pad_pressing_kiwi",
        "kiwi_to_lip",
        "over_mouth",
        "best_drain",
        "exit_error_m",
        "pour_travel_m",
        "shallow_lift",
        "pinch_depth_mm",
        "free_outlet",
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
        fruit = pose(env, "kiwi")[0]
        on_table = touching(env, "fruit_table") | (fruit[:, 2] - env.scene.env_origins[:, 2] < TABLE + 0.018)
        spilled = self.latch("spilled", on_table)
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

        # The fingers can wedge the kiwi into the bottom of the source.
        # Prefer an upper-wall pinch with room below it. At large angles the
        # finger should be on the high side so the low side is a clear outlet.
        pads = rig_pick.pad_positions(env)
        pinch = pads.mean(dim=1)
        depth, space = inner_clearance(pads)
        first = self.buffer("pinch_depth")
        first[:] = torch.where((first == 0) & lifted & inside, depth * 1000, first)
        shallow = self.latch("shallow_lift", lifted & inside & (space > 0.70))
        contact = touching(env, "pad_fruit", 0.08)
        clear = (~contact).float()
        grip = lift * inside * valid
        gain = 12 * self.peak("grip", grip)
        gain += 14 * self.peak("shallow", held * inside * space * clear * valid)
        # Assess clearance again under load. A transient shallow contact
        # while plunging into the fruit is not a viable pouring grip.
        gain += 48 * self.peak("clearance", grip * space)
        gain += 10 * self.peak("free", grip * clear)
        sq = pose(env, "object")[1]
        uphill = ((axis(sq, 0)[:, 2] * pinch[:, 0] + axis(sq, 1)[:, 2] * pinch[:, 1]) / 0.035).clamp(-1, 1)
        # Prefer a clear downhill half of the rim. Preserve part of the
        # score if the fruit brushes the pad on the way through.
        outlet = (0.15 + 0.85 * space) * (0.5 + 0.5 * uphill) * (0.65 + 0.35 * clear)

        # Use the live receiver and the projected exit, without a prescribed
        # wrist orientation, target pose, or motion schedule. A first passage
        # earns partial credit even before the first catch has been seen.
        delta = lip - mouth
        lateral = norm(delta[:, :2] + 0.035 * up[:, :2])
        gap = delta[:, 2]
        height = (0.065 - gap).clamp_min(0) + (gap - 0.14).clamp_min(0)
        miss = torch.hypot(lateral, height)
        closeness = torch.exp(-miss / 0.18)
        carrying = lifted & inside & ~exited & valid
        high = self.latch("high", carrying & (gap > 0.045) & (lateral < 0.065))
        tilted = self.latch("tilted", carrying & (tilt > math.radians(70)))
        steep = self.latch("steep", carrying & (tilt > math.radians(110)))
        pinned = self.latch("pinned", carrying & contact)
        free = self.latch("free_outlet", carrying & (tilt > 1.1) & (outlet > 0.55))
        score = pour_alignment(miss, tilt, outlet)
        # Keep part of the approach credit at risk while travelling. The
        # first valid exit locks it in so taking the shot remains worthwhile.
        previous = self.buffer("carry")
        credit = torch.where(exited, previous, grip * (10 + score))
        gain += 0.55 * (credit - previous) + 0.45 * self.peak("aim", score * carrying)
        previous.copy_(credit)

        # Score actual fruit travel out of the cup. There is no credit for a
        # second swing back to a previous maximum. Charge excess lip travel
        # up to a finite budget so recovery remains worthwhile.
        pouring = carrying | (out & valid)
        through = ((src[:, 2] - 0.050) / (RIM - 0.050)).clamp(0, 1)
        drain = through * pouring * (tilt > 1.1)
        self.peak("drain", drain)
        gain += 84 * self.peak("outward", drain * (0.25 + 0.75 * closeness))
        gain += 52 * self.peak("exit", (out & valid) * (0.35 + 0.65 * closeness))
        prev = self.buffer("lip", width=3)
        moving = self.buffer("moving", torch.bool)
        step = norm(lip - prev)
        closer = norm(prev - mouth) - norm(lip - mouth)
        excess = (step - closer).clamp_min(0) * moving * carrying
        self.buffer("travel").add_(step * moving * carrying)
        gain -= 9 * self.peak("detour", self.buffer("excess").add_(excess).clamp_max(4))
        moving.copy_(carrying)
        prev.copy_(lip)

        # Keep most of the discovery credit for a miss. Otherwise giving up
        # a well-aligned hover to try a pour costs more than the first exit.
        falling = exited & valid & (dst[:, 2] >= RIM - 0.015) & (dst[:, 2] < RIM + 0.20)
        error = torch.hypot(norm(dst[:, :2]), (dst[:, 2] - RIM).clamp_min(0) * 0.6)
        over = self.latch("over", falling & (norm(dst[:, :2]) < 0.024))
        self.peak("near", (0.50 - error).clamp_min(0) * falling)
        gain += 55 * self.peak("alignment", torch.exp(-error / 0.055) * falling)
        gain += 44 * self.peak("pass", entered.float()) + 42 * self.peak("settle", (count / 9).clamp_max(1))
        gain += 100 * self.peak("catch", caught.float())
        gain -= 20 * self.peak("lost", loaded * (~valid).float())
        gain -= 16 * self.peak("drop", (loaded & ~exited & (lift < 0.1) & ~held).float())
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
            steep,
            pinned,
            self.best["drain"] >= 0.6,
            over,
            self.best["drain"],
            0.5 - self.best["near"],
            self.buffer("travel"),
            shallow,
            first,
            free,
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
        self.scene.pad_fruit = sensor("Robot/follower_left_gripper_.*", "Kiwi")
        self.scene.fruit_table = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Kiwi", filter_shape_prim_expr=["{ENV_REGEX_NS}/TableGuard.*"]
        )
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
        self.rewards.reach.func = RimProgress
        self.rewards.reach.weight = 18.0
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
