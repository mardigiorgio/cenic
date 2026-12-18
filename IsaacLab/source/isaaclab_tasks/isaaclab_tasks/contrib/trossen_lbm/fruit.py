# SPDX-License-Identifier: BSD-3-Clause
"""Tip a free OXO board and roll two apples and a kiwi into a free Amuse bin."""

import torch

from isaaclab.managers import ObservationTermCfg, RewardTermCfg
from isaaclab.utils.configclass import configclass

from . import oxo
from .common import TABLE, EpisodeTerm, axis, item, local, norm, pose, safe, sensor, speed, touching
from .table import BIN_HEIGHT, BIN_Z, QUARTER_TURN, TableEnvCfg, bin_stands, finger_axis, in_bin, pads

CENTRE = (-0.02, -0.14)
BOARD_Z = TABLE + BIN_HEIGHT + 0.002
BOARD_HALF = oxo.WIDTH / 2
TARGET_Y = CENTRE[1] - 0.180
FRUIT = (("apple1", "apple", -0.071), ("kiwi", "kiwi", 0.0), ("apple2", "apple", 0.071))


# Resting orientations from passive settling, with each stem along the long
# edge of the board. The offsets are the extents of the rotated collision hulls.
REST = {
    "apple": (0.034067, (0.14941165, 0.51213314, 0.23688470, 0.81196148)),
    "kiwi": (0.025148, (-0.09579008, 0.65716585, -0.10783743, 0.73981646)),
}


def edge_access(here, forward, outward):
    """How much pad can engage the underside rather than pushing the board away."""
    alignment = (-(forward * outward).sum(dim=1)).clamp(0, 1)
    depth = BOARD_HALF - here[:, 0]
    height = here[:, 2]
    lateral = (here[:, 1].abs() - 0.07).clamp_min(0)
    # A vertical finger can get very close while leaning on the edge. Credit
    # available insertion length at the current finger angle. The nearest
    # unobstructed approach is around the exposed corner of the board.
    lower = torch.hypot(lateral, height + 0.024)
    edge_dist = torch.hypot(depth + 0.012, lower)
    below = (height < -0.004) & (height > -0.080)
    under = below & (depth > 0.0) & (depth < 0.070) & (lateral < 0.09)
    access = 0.30 * torch.exp(-edge_dist / 0.21) + 0.70 * torch.exp(-edge_dist / 0.058)
    # On an oblique approach it is the back of the finger that supports
    # the board. The pads can be several centimetres below it. Reward the
    # available overlap before the load is applied, across that whole gap.
    depth_score = (depth / 0.032).clamp(0, 1)
    insertion = under * depth_score * torch.exp(-lateral / 0.040)
    return access * alignment, insertion, under


def underside_proximity(here):
    """Credit a close approach from below before any actual overlap."""
    depth = BOARD_HALF - here[:, 0]
    height = here[:, 2]
    lateral = (here[:, 1].abs() - 0.07).clamp_min(0)
    lower = torch.hypot(lateral, height + 0.024)
    engagement = torch.hypot(depth - 0.021, lower)
    below = (height < -0.004) & (height > -0.080)
    return torch.exp(-engagement / 0.035) * below * ((depth + 0.015) / 0.030).clamp(0, 1)


def pivot_quality(rise, slope, slide):
    """Separate rotating the board from pushing it flat across both bins."""
    pitch = (slope / 0.075).clamp(0, 1)
    raised = (rise / 0.018).clamp(0, 1)
    pivot = torch.minimum(raised, pitch)
    return pivot * torch.exp(-(slide - 0.016).clamp_min(0) / 0.038)


def leverage(here, cosine):
    """Reward horizontal room under the edge for a complete pad to lift it."""
    depth = BOARD_HALF - here[:, 0]
    height = here[:, 2]
    inset = ((depth + 0.003) / 0.027).clamp(0, 1)
    underneath = (height < -0.004) & (depth < 0.07) & (here[:, 1].abs() < 0.14)
    return inset * underneath * cosine.clamp(0, 1).pow(7) * torch.exp(-(height + 0.022).abs() / 0.036)


def fruit_obs(env):
    board, q = pose(env, "object")
    target, bq = pose(env, "target")
    support, sq = pose(env, "support")
    finger = pads(env).mean(dim=1)
    features = [
        axis(q, 0),
        axis(q),
        local(env, "object", finger),
        target - board,
        axis(bq, 0),
        axis(bq),
        support - board,
        axis(sq),
        env.scene["object"].data.root_ang_vel_w.torch * 0.1,
    ]
    for name, _, _ in FRUIT:
        fruit, fq = pose(env, name)
        data = env.scene[name].data
        features.extend(
            (
                local(env, "object", fruit),
                fruit - target,
                axis(fq),
                data.root_lin_vel_w.torch,
                data.root_ang_vel_w.torch * 0.05,
            )
        )
    return safe(torch.cat(features, dim=1)).clamp(-1, 1)


class TransferReward(EpisodeTerm):
    """Only the board may be manipulated. Each fruit has to leave it and settle inside."""

    names = (
        "board_touch",
        "below_edge",
        "upward_load",
        "approach_angle_deg",
        "max_slide_mm",
        "pad_depth_mm",
        "deep_support",
        "board_lift",
        "board_tilt",
        "max_tilt_deg",
        "direct_touch",
        "bin_tipped",
        "apple1_rolled",
        "kiwi_rolled",
        "apple2_rolled",
        "apple1_in",
        "kiwi_in",
        "apple2_in",
        "one_in",
        "two_in",
        "three_in",
        "board_free",
        "success_rate",
    )

    def score(self, env, name, mesh, tilted, spin_axis, valid):
        point, _ = pose(env, name)
        rel = local(env, "object", point)
        inside, _ = in_bin(env, name, mesh, "target")
        # Rolling along the short side toward the receiver spins about the long
        # side. Integrate relative spin only near the deck, ignoring free flight.
        angular = env.scene[name].data.root_ang_vel_w.torch - env.scene["object"].data.root_ang_vel_w.torch
        on_deck = (
            (rel[:, 0].abs() < BOARD_HALF + 0.01)
            & (rel[:, 1].abs() <= oxo.LENGTH / 2)
            & (rel[:, 2] > 0.02)
            & (rel[:, 2] < 0.055)
        )
        turn = self.buffer(name + "_turn")
        turn += (angular * spin_axis).sum(dim=1).clamp(-30, 30) * env.step_dt * on_deck * tilted
        toward = ((-rel[:, 0] - 0.012) / (BOARD_HALF - 0.012)).clamp(0, 1)
        roll = (turn / 0.6).clamp(0, 1)
        rolling = tilted & valid & on_deck
        rolled = self.latch(name + "_rolled", rolling & (turn > 0.18) & (toward > 0.35))
        settled = inside & rolled & touching(env, name + "_bin") & valid & (speed(env, name) < 0.05)
        count = self.consecutive(name + "_count", settled)
        held = count >= 12
        gain = self.peak(name + "_progress", rolling * (14 * toward + 7 * roll))
        gain += 24 * self.peak(name + "_enter", (rolled & valid & inside).float())
        gain += 32 * self.peak(name + "_stay", (count / 12).clamp_max(1))
        return gain, rolled, held

    def __call__(self, env):
        board, q = pose(env, "object")
        target, bq = pose(env, "target")
        points = pads(env)
        pad = points.mean(dim=1)
        here = local(env, "object", pad)
        # Distance to the accessible underside of the raised edge. Reaching the
        # top surface or a side edge gives no lift or transfer credit.
        offset = torch.stack(
            (here[:, 0] - BOARD_HALF + 0.016, (here[:, 1].abs() - 0.06).clamp_min(0), here[:, 2] + 0.014), dim=-1
        )
        reach = norm(offset)
        forward = finger_axis(env)
        outward = axis(q, 0)
        access, insertion, under = edge_access(here, forward, outward)
        below = self.latch("below", under)
        touched = touching(env, "pad_object_contact")
        # With the fingers beneath the edge, transferring an upward load to
        # the board requires a downward reaction on the gripper.
        force = env.scene.sensors["pad_object_contact"].data.force_matrix_w.torch
        supported = (force.sum(dim=(1, 2)) * axis(q)).sum(dim=-1) < -0.035
        manipulation = self.latch(
            "touch",
            touched
            & (under | (supported & (here[:, 0] < BOARD_HALF + 0.005) & (here[:, 2] < 0)))
            & (here[:, 0] > BOARD_HALF - 0.07),
        )
        loaded = self.latch("load", supported & under & touched)
        # Best incident angle at the exposed edge before any substantial lift.
        cosine = -(forward * outward).sum(dim=1)
        self.peak("incidence", cosine.clamp(0, 1) * (reach < 0.05) * (here[:, 2] < 0))
        direct = self.latch("hit", touching(env, "direct"))
        tipped = self.latch("tip", axis(bq)[:, 2] < 0.80)
        valid = ~direct & ~tipped & ~env.reset_terminated
        slope = outward[:, 2]
        rise = board[:, 2] + BOARD_HALF * slope - env.scene.env_origins[:, 2] - BOARD_Z
        lift = (rise / 0.07).clamp(0, 1)
        # The receiving lip can only act as a pivot while the board overlaps
        # it. Early contact that shoves the board away earns little grip credit.
        spacing = board - target
        slide = torch.hypot(spacing[:, 0], spacing[:, 1] - (CENTRE[1] - TARGET_Y))
        self.peak("slide", slide)
        centered = torch.exp(-(slide - 0.005).clamp_min(0) / 0.018)
        controlled = manipulation & touched & valid & (axis(q)[:, 2] > 0.7)
        lifted = self.latch("lifted", controlled & (rise > 0.015))
        tilted = self.latch("tilted", lifted & valid & (slope > 0.055))
        gain = self.peak("approach", 24 * torch.exp(-reach / 0.24) + 24 * torch.exp(-reach / 0.045))
        gain += 34 * self.peak("clearance", access * valid)
        gain += 24 * self.peak("underside", underside_proximity(here) * valid)
        # A glancing load is easy to achieve against the narrow vertical
        # edge. It contributes little until there is room to pivot.
        overlap = insertion * valid
        self.peak("overlap", (BOARD_HALF - here[:, 0]) * under * valid)
        deep = self.latch("deep", supported & (overlap > 0.5))
        gain += 52 * self.peak("below", overlap * (0.65 + 0.35 * centered))
        gain += 34 * self.peak("seat", overlap * supported)
        gain += 10 * self.peak("load", (supported & under & valid).float())
        gain += 12 * self.peak("contact", (valid & manipulation).float())
        gain += 16 * self.peak("lever", leverage(here, cosine) * centered * valid)
        gain += 38 * self.peak("raise", controlled * lift)
        gain += 35 * self.peak("pitch", controlled * (slope / 0.28).clamp(0, 1))
        gain += 46 * self.peak("pivot", controlled * pivot_quality(rise, slope, slide))
        self.peak("angle", torch.asin(slope.clamp(0, 1)).rad2deg() * controlled)
        gain -= 18 * self.peak("penalty", direct.float() + tipped.float())
        gain -= 14 * self.peak("drift", ((slide - 0.012) / 0.070).clamp(0, 1))

        rolls, seated = [], []
        spin_axis = -axis(q, 1)
        for name, mesh, _ in FRUIT:
            reward, rolled, held = self.score(env, name, mesh, tilted, spin_axis, valid)
            rolls.append(rolled)
            seated.append(held)
            gain += reward
        total = torch.stack(seated, dim=-1).sum(dim=1)
        free = ~touched & (reach > 0.07)
        stable = (
            bin_stands(env, "target")
            & bin_stands(env, "support")
            & (speed(env, "object") < 0.04)
            & (axis(q)[:, 2] > 0.97)
            & touching(env, "board_support")
        )
        done = self.consecutive("done", (total == 3) & stable & free & valid) >= 15
        gain += 14 * self.peak("withdraw", (total == 3) * (reach / 0.1).clamp_max(1))
        gain += 100 * self.peak("finish", done.float())
        self.record(
            manipulation,
            below,
            loaded,
            torch.acos(self.best["incidence"]).rad2deg(),
            1000 * self.best["slide"],
            1000 * self.best["overlap"],
            deep,
            lifted,
            tilted,
            self.best["angle"],
            direct,
            tipped,
            *rolls,
            *seated,
            total >= 1,
            total >= 2,
            total == 3,
            free,
            done,
        )
        return safe(gain) / env.step_dt + 15 * done


@configclass
class FruitTransferEnvCfg(TableEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.configure(20.0, eye=(0.57, -0.49, 0.50), lookat=(-0.02, -0.16, 0.14))
        template = self.scene.object
        self.scene.object = item(template, "Object", "board", (*CENTRE, BOARD_Z), QUARTER_TURN)
        # Both bins are upright and movable. The board overlaps the receiving
        # bin's near rim by 31 mm. The arm can get under the opposite edge.
        self.scene.target = item(template, "Target", "blue_bin", (CENTRE[0], TARGET_Y, BIN_Z))
        self.scene.support = item(template, "Support", "red_bin", (CENTRE[0], CENTRE[1] - 0.01, BIN_Z))
        self.scene.board_support = sensor("Object", "Support")
        self.scene.direct = sensor("Robot/follower_left_.*", "Fruit.*")
        for name, mesh, dx in FRUIT:
            # Long axes across the direction of travel put all three on their sides.
            radius, rot = REST[mesh]
            z = BOARD_Z + oxo.THICKNESS + radius + 0.0004
            pos = (CENTRE[0] + dx, CENTRE[1] - 0.012, z)
            prim = "Fruit" + name.title()
            setattr(self.scene, name, item(template, prim, mesh, pos, rot))
            setattr(self.scene, name + "_bin", sensor(prim, "Target"))
        self.observations.policy.fruit = ObservationTermCfg(func=fruit_obs)
        self.rewards.task = RewardTermCfg(func=TransferReward, weight=1.0)


@configclass
class FruitTransferEnvCfgPlay(FruitTransferEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
