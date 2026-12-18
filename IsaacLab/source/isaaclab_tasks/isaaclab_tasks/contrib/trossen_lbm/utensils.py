# SPDX-License-Identifier: BSD-3-Clause
"""Extract a blue-handled fork and spoon from the same mug and sort into two free bins."""

import math

import torch

from isaaclab.managers import ObservationTermCfg, RewardTermCfg
from isaaclab.utils.configclass import configclass

from ..trossen_mug_lift.trossen_mug_lift_env_cfg import OBJECT_SPLIT_BASE_USD_PATH
from .common import TABLE, EpisodeTerm, axis, item, local, norm, pose, safe, sensor, speed, touching
from .table import BIN_Z, QUARTER_TURN, TableEnvCfg, bin_stands, clamp, in_bin, jaw, pads, release_quality

CUP_XY = (-0.02, 0.06)
TOOLS = (("fork", "object", "pad_object_contact"), ("spoon", "spoon", "pad_spoon"))


def standing_tool(side):
    """Head down, with the two handles fanned out on opposite sides of the mug."""
    tilt = math.radians(10)
    dx = 0.0125 + 0.149 * math.sin(tilt)
    dz = 0.017 + 0.149 * math.cos(tilt)
    pos = (CUP_XY[0] + side * dx, CUP_XY[1], TABLE + 0.001 + dz)
    y, w = math.sin(-math.pi / 4 - tilt / 2), math.cos(-math.pi / 4 - tilt / 2)
    return pos, (0, y, 0, w) if side < 0 else (-y, 0, w, 0)


def handle_alignment(points, origin, direction):
    """Distance and opposed pad clearance around the exposed handle segment."""
    middle = points.mean(dim=1)
    along = ((middle - origin) * direction).sum(dim=1).clamp(-0.022, 0.025)
    delta = origin + along[:, None] * direction - middle
    distance = norm(delta)
    normal = jaw(points)
    transverse = 1 - (normal * direction).sum(dim=1).square()
    across = (delta * normal).sum(dim=1).abs()
    # Two closed fingers beside the handle are about as close as two open
    # fingers around it. Only the latter leave space for the handle to enter.
    half_width = 0.5 * norm(points[:, 0] - points[:, 1])
    room = ((half_width - across - 0.003) / 0.010).clamp(0, 1)
    centered = torch.exp(-distance / 0.032) * transverse * room
    broad = 14 * torch.exp(-distance / 0.24) + 10 * torch.exp(-distance / 0.06) * transverse
    return distance, broad + 22 * centered, centered


def approach_quality(left, right, left_sorted, right_sorted):
    """Pay for the better of two simultaneous opportunities, in either order.

    Sweeping across all the handles before extracting anything should be
    worth no more than approaching the first one well. A tool resting in
    its bin frees the hand for the other one.
    """
    return torch.maximum(left, right), torch.maximum(left * right_sorted, right * left_sorted)


def handle_grip(env, contact, points, distance):
    """An angled tool can wedge against both fingers of a fully open hand."""
    gripper = env.action_manager.get_term("gripper_action")
    width = norm(points[:, 0] - points[:, 1])
    # The two handle hulls are 16.4 by 14.2 mm across. Allow oblique grasps
    # while excluding straddling the length of the handle at the 42 mm span.
    pinched = gripper._closed[:, 0] & (width < 0.026) & (distance < 0.033)
    return pinched & clamp(env, contact, points)


def closing_quality(env, between):
    """Give partial credit inside the latch dead band only with a handle between the pads."""
    grip = env.action_manager.get_term("gripper_action")
    threshold = grip.cfg.binary_latch_close or grip.cfg.binary_latch
    request = -grip.raw_actions.mean(dim=1) / threshold
    return between * torch.where(grip._closed[:, 0], 1.0, 0.7 * torch.sigmoid(4 * request - 1))


def tool_obs(env):
    points = pads(env)
    cup, cq = pose(env, "cup")
    features = [cup - env.scene.env_origins, axis(cq), jaw(points)]
    for kind, obj, contact in TOOLS:
        p, q = pose(env, obj)
        bucket, bq = pose(env, kind + "_bin")
        handle = axis(q, 0)
        centre = p - 0.05 * handle
        features.extend(
            (
                handle,
                axis(q),
                p - cup,
                points.mean(dim=1) - p,
                centre - bucket,
                axis(bq, 0),
                env.scene[obj].data.root_lin_vel_w.torch,
                touching(env, contact).float()[:, None],
                touching(env, kind + "_inside").float()[:, None],
            )
        )
    return safe(torch.cat(features, dim=1)).clamp(-1, 1)


class SortReward(EpisodeTerm):
    """The targets stay active together. Either utensil can be extracted first."""

    names = (
        "fork_grasp",
        "fork_clear",
        "fork_above",
        "fork_released",
        "fork_sorted",
        "spoon_grasp",
        "spoon_clear",
        "spoon_above",
        "spoon_released",
        "spoon_sorted",
        "fork_aligned",
        "spoon_aligned",
        "fork_firm",
        "spoon_firm",
        "one_sorted",
        "cup_tipped",
        "both_in",
        "fork_clean_clear",
        "spoon_clean_clear",
        "success_rate",
    )

    def score(self, env, points, kind, obj, contact, cup, upright, steady, valid):
        target = kind + "_bin"
        p, q = pose(env, obj)
        direction = axis(q, 0)
        head = p - 0.149 * direction
        centre = p - 0.05 * direction
        distance, reach, between = handle_alignment(points, p, direction)
        lined_up = self.latch(kind + "_aligned", (between > 0.40) & valid)
        clamped = handle_grip(env, contact, points, distance)
        grasped = self.latch(kind + "_grasp", clamped)
        # Contact with the handle has to begin while the head is still
        # inside the upright mug. A fallen utensil cannot earn extraction.
        tip = local(env, "cup", head)
        seated = (norm(tip[:, :2]) < 0.034) & (tip[:, 2] > 0.005) & (tip[:, 2] < 0.097)
        free = ~touching(env, contact)
        grace = self.consecutive(kind + "_flight", free)
        pickup = self.buffer(kind + "_pickup", torch.bool)
        pickup[:] = ((pickup & (grace < 3)) | (clamped & seated)) & upright & valid
        purchase = self.consecutive(kind + "_purchase", clamped & pickup)
        firm = self.latch(kind + "_firm", purchase >= 4)
        close = closing_quality(env, between) * seated
        reach = (reach + 15 * between * steady + 22 * close) * upright * valid
        cup_base = torch.maximum(cup[:, 2], env.scene.env_origins[:, 2] + TABLE)
        lifted = ((head[:, 2] - cup_base - 0.014) / 0.111).clamp(0, 1)
        # The current extraction must have its own sustained clamp. An old
        # grip in a failed attempt cannot qualify a one-frame knock later.
        secure = self.buffer(kind + "_secure", torch.bool)
        secure[:] = pickup & (secure | (purchase >= 4))
        cleared = self.latch(kind + "_clear", secure & clamped & (lifted >= 1))
        holding = clamped & (pickup | cleared)
        delta = local(env, target, centre)
        lateral = norm(delta[:, :2])
        above = self.latch(kind + "_above", cleared & clamped & (lateral < 0.065))
        inside, bottom = in_bin(env, obj, kind, target)
        contact_bin = touching(env, kind + "_inside")
        quiet = speed(env, obj) < 0.05
        settled = inside & cleared & free & contact_bin & quiet & bin_stands(env, target) & valid
        count = self.consecutive(kind + "_count", settled)
        sorted_now = count >= 12
        released = self.latch(kind + "_released", inside & cleared & free & valid)

        # Interpolate from lifting clear to carrying the centre over the long
        # dimension of the correct bin. Dropping in transit gives the credit back.
        long_axis = axis(pose(env, target)[1], 0)
        alignment = (long_axis * direction).sum(dim=1).abs()
        error = torch.hypot(lateral, (delta[:, 2] - 0.105).clamp_min(0))
        place = torch.exp(-error / 0.16) * (30 + 20 * alignment) + 22 * torch.exp(-error / 0.045)
        transfer = torch.where(cleared, 1.0, lifted.square())
        carry = holding * (12 * lifted + 10 * cleared + transfer * place)
        supported = cleared & (lateral < 0.065) & (bottom < 0.065) & contact_bin
        carry = torch.where(supported, torch.maximum(carry, 80 + 14 * alignment), carry)
        carry = torch.where(settled, 94.0, carry)
        # Retain credit briefly across first impact or a clean drop into the bin.
        previous = self.buffer(kind + "_previous")
        flight = above & free & (grace <= 8) & (lateral < 0.08) & ~env.reset_time_outs
        carry = torch.where(flight, torch.maximum(previous, carry), carry)
        gain = carry - previous
        previous.copy_(carry)
        gain += 20 * self.peak(kind + "_pinch", (clamped & pickup).float())
        gain += 22 * self.peak(kind + "_support", (purchase / 6).clamp_max(1))
        gain += 38 * self.peak(kind + "_extract", holding * lifted)
        gain += 20 * self.peak(kind + "_aim", holding * transfer * place / 72)
        # Release is chosen by the policy. Pay for progressing through the
        # latch's dead band only over a bin that can actually catch this tool.
        ready = above & (lateral < 0.055) & (alignment > 0.65) & (bottom < 0.12)
        gain += 24 * self.peak(kind + "_let_go", release_quality(env, free) * ready)
        gain += 85 * self.peak(kind + "_settle", (count / 12).clamp_max(1))
        return gain, (grasped, cleared, above, released, sorted_now), lined_up, firm, reach, seated

    def __call__(self, env):
        points = pads(env)
        cup, q = pose(env, "cup")
        tipped = self.latch("tipped", axis(q)[:, 2] < 0.6)
        standing = (axis(q)[:, 2] > 0.96) & (speed(env, "cup") < 0.05)
        valid = ~env.reset_terminated
        up = axis(q)[:, 2]
        upright = up > 0.85
        prev = self.buffer("hand", width=3)
        mid = points.mean(dim=1)
        steady = torch.exp(-norm(mid - prev) / (0.10 * env.step_dt))
        prev.copy_(mid)
        fork, f, fork_aligned, fork_firm, f_reach, f_in = self.score(
            env, points, *TOOLS[0], cup, upright, steady, valid
        )
        spoon, s, spoon_aligned, spoon_firm, s_reach, s_in = self.score(
            env, points, *TOOLS[1], cup, upright, steady, valid
        )
        first, second = approach_quality(f_reach, s_reach, f[-1], s[-1])
        both = f[-1] & s[-1]
        released = ~env.action_manager.get_term("gripper_action")._closed[:, 0]
        clear = (
            torch.minimum(
                norm(points.mean(dim=1) - pose(env, "object")[0]), norm(points.mean(dim=1) - pose(env, "spoon")[0])
            )
            > 0.065
        )
        complete = self.consecutive("both", both & standing & released & clear & valid) >= 18
        # Preserve access to the other tool. Either order earns the same
        # bonus, and a bumped holder can recover without a reset.
        clean_f = self.consecutive("clean_f", valid & standing & f[1] & (s_in | s[-1]))
        clean_s = self.consecutive("clean_s", valid & standing & s[1] & (f_in | f[-1]))
        gain = fork + spoon + self.peak("first", first) + self.peak("second", second)
        gain += 38 * self.peak("clean_f", (clean_f / 10).clamp_max(1))
        gain += 38 * self.peak("clean_s", (clean_s / 10).clamp_max(1))
        self.record(
            *f,
            *s,
            fork_aligned,
            spoon_aligned,
            fork_firm,
            spoon_firm,
            f[-1] | s[-1],
            tipped,
            both,
            self.best["clean_f"] >= 1,
            self.best["clean_s"] >= 1,
            complete,
        )
        gain += 150 * self.peak("done", complete.float())
        gain -= 28 * self.peak("fall", ((0.985 - up) / 0.30).clamp(0, 1))
        return safe(gain) / env.step_dt + 16 * complete


@configclass
class UtensilSortEnvCfg(TableEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.configure(40.0, eye=(0.22, -0.60, 0.56), lookat=(-0.02, 0.05, 0.14))
        mug = self.scene.object
        mug.spawn.usd_path = OBJECT_SPLIT_BASE_USD_PATH
        self.scene.cup = item(mug, "Cup", "mug", (*CUP_XY, TABLE + 0.001), QUARTER_TURN)
        self.scene.object = item(mug, "Object", "fork", *standing_tool(-1))
        self.scene.spoon = item(mug, "Spoon", "spoon", *standing_tool(1))
        self.scene.fork_bin = item(mug, "ForkBin", "blue_bin", (-0.205, 0.045, BIN_Z), QUARTER_TURN)
        self.scene.spoon_bin = item(mug, "SpoonBin", "red_bin", (0.165, 0.045, BIN_Z), QUARTER_TURN)
        self.scene.pad_spoon = sensor("Robot/follower_left_gripper_.*", "Spoon")
        self.scene.fork_inside = sensor("Object", "ForkBin")
        self.scene.spoon_inside = sensor("Spoon", "SpoonBin")
        self.observations.policy.tools = ObservationTermCfg(func=tool_obs)
        self.rewards.task = RewardTermCfg(func=SortReward, weight=1.0)


@configclass
class UtensilSortEnvCfgPlay(UtensilSortEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
