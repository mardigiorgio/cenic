# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The deployed vision student: raw camera frames and joint readings in, joint targets out.

Pure torch + numpy, no Isaac Lab import: this file and an export directory (``policy.pt``
+ ``spec.json`` from ``scripts/probes/export_vision_student.py``) are all the rig needs.
The observation is rebuilt exactly as the training env built it (the exporter verifies
this against a sim rollout, step by step): relative joint positions and velocities, the
constant goal command and the last raw action, each with a K-step history flattened
oldest first; every camera frame cropped to the table box the spec names for that
camera, area-resized to the student's resolution, scaled to [0, 1] with its per-channel
mean removed (``table_view_tensor``, the one image path on both sides of the contract).

  rt = VisionStudentRuntime("<export dir>")
  rt.reset()
  out = rt.step({"cam_high": rgb_hw3_uint8, "cam_low": ..., "cam_wrist": ...}, joint_pos, joint_vel)
  out["arm_targets"], out["gripper_targets"]   # radians / metres, in spec["actions"][*]["joint_names"] order

For bundles with command_profile the caller must pass profiled=True. arm_targets
are final six-axis commands before firmware interpolation. arm_goal is the
unprofiled target for diagnostics. Stop on any error. Reset only at rest.

Three parts of a spec are optional, and a spec without them runs as before:

- ``actions.<group>.binary``: the group is one latched open/close decision (the sim's
  ``FirmwareJointPositionAction`` with ``binary``): it closes when the mean of its raw actions falls
  below ``-latch_close``, opens when it rises above ``latch_open``, otherwise keeps its state, and
  starts in the state its joints are in at the first step; every joint's target is ``close`` or ``open``.
- the student term ``action_anchor``: the arm targets a zero action commands (the arm group's
  offset), relative to the default pose, in action units.
- ``handover``: the move the loop makes before the policy acts, by the same targets the policy would
  send: for ``seconds`` the arm follows joint-space lines from where it stands through
  ``waypoints_arm_q`` (``segment_seconds`` each) to the arm group's offset and stays there, with
  ``gripper_raw`` as the gripper's raw action; with ``fresh`` the policy then starts as at an episode
  start (history refilled with the current reading, last action zero).
"""

from __future__ import annotations

import importlib.util
import json
import os
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F


@lru_cache(maxsize=1)
def _profile_class():
    # Probes load an exported runtime by filename, without adding the bundle to sys.path.
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rig_command_profile.py")
    spec = importlib.util.spec_from_file_location("rig_command_profile", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RigCommandProfile


def box_px(box, w: int, h: int) -> tuple[int, int, int, int]:
    """Pixel bounds of a normalized (x0, y0, x1, y1) box in a w x h frame."""
    return (int(round(box[0] * w)), int(round(box[1] * h)), int(round(box[2] * w)), int(round(box[3] * h)))


def table_view_tensor(rgb_hw3_uint8: np.ndarray, box, out_hw: tuple[int, int], device) -> torch.Tensor:
    """(H, W, 3) uint8 -> (3, h, w) float: the normalized box cropped out, area-resized to
    out_hw, scaled to [0, 1], per-channel mean removed. The frame may be any size: the
    sim renders small, the rig's D405 streams 640 x 480, the box is the same fraction."""
    h, w = rgb_hw3_uint8.shape[:2]
    x0, y0, x1, y1 = box_px(box, w, h)
    crop = torch.as_tensor(np.ascontiguousarray(rgb_hw3_uint8[y0:y1, x0:x1, :3]), device=device).float()
    img = F.interpolate(crop.permute(2, 0, 1).unsqueeze(0), size=out_hw, mode="area")[0] / 255.0
    return img - img.mean(dim=(1, 2), keepdim=True)


def student_view_uint8(rgb_hw3_uint8: np.ndarray, box, out_hw: tuple[int, int]) -> np.ndarray:
    """What the student sees, as an (h, w, 3) uint8 image for a human to look at."""
    h, w = rgb_hw3_uint8.shape[:2]
    x0, y0, x1, y1 = box_px(box, w, h)
    crop = torch.as_tensor(np.ascontiguousarray(rgb_hw3_uint8[y0:y1, x0:x1, :3])).float()
    img = F.interpolate(crop.permute(2, 0, 1).unsqueeze(0), size=out_hw, mode="area")[0]
    return img.permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()


class VisionStudentRuntime:
    def __init__(self, export_dir: str, device: str = "cpu", *, profiled=False, _export_check=False):
        with open(os.path.join(export_dir, "spec.json")) as f:
            self.spec = json.load(f)
        profile = self.spec.get("command_profile")
        self._shared_gripper = bool(profile and profile.get("shared_gripper"))
        self._profile = None
        if (profile is not None) != profiled or (profiled and not profile):
            raise ValueError("Bundle and caller disagree on command shaping. A profiled runtime supplies final arm setpoints.")
        if profiled:
            self.spec["actions"] = profile["actions"]
            if profile["version"] != "discrete_brake_v1" or self.spec["deploy"]["command_source"] != "runtime":
                raise ValueError("Unsupported command profile")
            if not _export_check and self.spec.get("contract_check", {}).get("pass") is not True:
                raise ValueError("Incomplete or failed export check")
            if not (np.isclose(profile["period_s"], 1 / 30) and np.isclose(self.spec["control_hz"], 30)
                    and 0 < profile["vel_cap_rad_s"] <= 0.5 and 0 < profile["acc_cap_rad_s2"] <= 1.0
                    and 0 < profile["lead_rad"] <= 0.3 and self.spec["deploy"]["goal_time_periods"] == 3):
                raise ValueError("Invalid slow rig settings")
        self.device = torch.device(device)
        self.model = torch.jit.load(os.path.join(export_dir, "policy.pt"), map_location=self.device).eval()
        s = self.spec
        self.joint_names: list[str] = s["joints"]["names"]
        self._default_pos = torch.tensor(s["joints"]["default_pos"], dtype=torch.float32, device=self.device)
        self._default_vel = torch.tensor(s["joints"]["default_vel"], dtype=torch.float32, device=self.device)
        self._command = torch.tensor(s["command"], dtype=torch.float32, device=self.device)
        self.history_length: int = int(s["history_length"])
        self.terms: list[dict] = s["student_terms"]
        self.cameras: list[str] = s["obs_groups_2d"]
        self.image_hw = (int(s["image"]["height"]), int(s["image"]["width"]))
        # per-camera table crop; a spec without one means the whole frame
        crops = s["image"].get("crop", {})
        self.crop: dict[str, tuple] = {c: tuple(crops.get(c, (0.0, 0.0, 1.0, 1.0))) for c in self.cameras}
        self.action_dim: int = int(s["action_dim"])
        self.raw_clip: float = float(s["raw_action_clip"])
        self._actions = {
            name: {
                "names": a["joint_names"],
                "slice": slice(a["slice"][0], a["slice"][1]),
                "scale": torch.tensor(a["scale"], dtype=torch.float32, device=self.device),
                "offset": torch.tensor(a["offset"], dtype=torch.float32, device=self.device),
                "clip": torch.tensor(a["clip"], dtype=torch.float32, device=self.device),
                "relative_step": float(a.get("relative_step", 0.0)),
                "binary": a.get("binary"),
                # where the group's joints sit in the joint readings (None: the readings do not carry them all)
                "index": (
                    [self.joint_names.index(n) for n in a["joint_names"]]
                    if all(n in self.joint_names for n in a["joint_names"])
                    else None
                ),
            }
            for name, a in s["actions"].items()
        }
        arm = self._actions.get("arm")
        if profiled:
            if arm is None or arm["index"] is None or len(set(arm["index"])) != 6 or arm["relative_step"]:
                raise ValueError("Profile needs six distinct arm joints with absolute targets")
            self._profile = _profile_class()(
                profile["period_s"], profile["vel_cap_rad_s"], profile["acc_cap_rad_s2"],
                profile["lead_rad"], profile["lower"], profile["upper"],
            )
        self._anchor = None
        if arm is not None and arm["index"] is not None:
            idx = torch.tensor(arm["index"], dtype=torch.long, device=self.device)
            self._anchor = ((arm["offset"] - self._default_pos[idx]) / arm["scale"]).clamp(
                -self.raw_clip, self.raw_clip
            )
        h = s.get("handover")
        self._handover = None
        if h:
            hz = float(s["control_hz"])
            times = [0.0]
            for seg in h.get("segment_seconds", []):
                times.append(times[-1] + float(seg))
            self._handover = {
                "steps": int(round(float(h["seconds"]) * hz)),
                "period": 1.0 / hz,
                "waypoints": [
                    torch.tensor(w, dtype=torch.float32, device=self.device) for w in h.get("waypoints_arm_q", [])
                ],
                "times": times,
                "gripper_raw": float(h.get("gripper_raw", 0.0)),
                "fresh": bool(h.get("fresh", False)),
            }
            if self._handover["waypoints"] and len(times) != len(self._handover["waypoints"]) + 2:
                raise ValueError("handover: one segment time per waypoint and one for the last line to the offset")
        self.reset()

    def reset(self) -> None:
        # Reset only between stationary trials. A fresh observation history at
        # handover does not reset the command, its velocity or the gripper latch.
        self._first_command = True
        self._faulted = False
        self._history: dict[str, torch.Tensor | None] = {t["name"]: None for t in self.terms}
        self.last_action = torch.zeros(self.action_dim, dtype=torch.float32, device=self.device)
        # relative action groups integrate their target from the default pose (the offset)
        self._rel_target = {n: a["offset"].clone() for n, a in self._actions.items() if a["relative_step"] > 0.0}
        # latched groups take their state from the joints at the first step
        self._closed: dict[str, bool | None] = {n: None for n, a in self._actions.items() if a["binary"]}
        self._k = 0
        self._q_start: torch.Tensor | None = None
        self.phase = "handover" if self._handover and self._handover["steps"] > 0 else "policy"

    # ---------------------------------------------------------------- observation
    def _term_value(self, name: str, joint_pos: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
        if name == "joint_pos":
            return joint_pos - self._default_pos
        if name == "joint_vel":
            return joint_vel - self._default_vel
        if name == "target_object_position":
            return self._command
        if name == "actions":
            return self.last_action.clamp(-self.raw_clip, self.raw_clip)
        if name == "action_anchor":
            if self._anchor is None:
                raise KeyError("the term action_anchor needs an arm action group")
            return self._anchor
        raise KeyError(f"unknown student term {name!r}")

    def _push(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Append to the term's K-step history (first push fills every slot) and return it
        flattened oldest first, like Isaac Lab's CircularBuffer + flatten_history_dim."""
        buf = self._history[name]
        if buf is None:
            buf = x.unsqueeze(0).repeat(self.history_length, 1)
        else:
            buf = torch.cat([buf[1:], x.unsqueeze(0)], dim=0)
        self._history[name] = buf
        return buf.reshape(-1)

    def image_tensor(self, rgb_hw3_uint8: np.ndarray, camera: str) -> torch.Tensor:
        """(H, W, 3) uint8 frame of any size -> (3, h, w) float the student takes."""
        return table_view_tensor(rgb_hw3_uint8, self.crop[camera], self.image_hw, self.device)

    def student_view(self, rgb_hw3_uint8: np.ndarray, camera: str) -> np.ndarray:
        return student_view_uint8(rgb_hw3_uint8, self.crop[camera], self.image_hw)

    def observe(
        self, images: dict[str, np.ndarray] | None, joint_pos, joint_vel
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        jp = torch.as_tensor(np.asarray(joint_pos, dtype=np.float32), device=self.device)
        jv = torch.as_tensor(np.asarray(joint_vel, dtype=np.float32), device=self.device)
        parts = []
        for t in self.terms:
            x = self._term_value(t["name"], jp, jv)
            if x.numel() != t["dim"]:
                raise ValueError(f"term {t['name']} has {x.numel()} values, the student expects {t['dim']}")
            parts.append(self._push(t["name"], x) if self.history_length > 0 else x)
        obs_1d = torch.cat(parts, dim=0).unsqueeze(0)
        obs_2d = [self.image_tensor(images[c], c).unsqueeze(0) for c in self.cameras] if self.cameras else []
        return obs_1d, obs_2d

    # ---------------------------------------------------------------- control step
    def _handover_action(self, joint_pos: torch.Tensor) -> torch.Tensor:
        """The raw action of handover step ``self._k``: the arm on its joint-space lines, the gripper's raw action."""
        h, arm = self._handover, self._actions["arm"]
        raw = torch.zeros(self.action_dim, dtype=torch.float32, device=self.device)
        if "gripper" in self._actions:
            raw[self._actions["gripper"]["slice"]] = h["gripper_raw"]
        if h["waypoints"]:
            knots = [self._q_start] + h["waypoints"] + [arm["offset"]]
            times = h["times"]
            t = self._k * h["period"]
            seg = max(0, min(len(times) - 2, sum(t > tk for tk in times[1:])))
            frac = min(1.0, max(0.0, (t - times[seg]) / max(times[seg + 1] - times[seg], 1e-6)))
            target = knots[seg] + (knots[seg + 1] - knots[seg]) * frac
            raw[arm["slice"]] = (target - arm["offset"]) / arm["scale"]
        return raw

    @torch.no_grad()
    def step(self, images: dict[str, np.ndarray], joint_pos, joint_vel) -> dict:
        if self._profile is not None:
            if self._faulted:
                raise RuntimeError("Command fault latched")
            # Any exception leaves the trial faulted, even if the caller catches it.
            self._faulted = True
            for reading in (joint_pos, joint_vel):
                v = np.asarray(reading, dtype=np.float32)
                if v.shape != (len(self.joint_names),) or not np.isfinite(v).all():
                    raise ValueError("Invalid joint observation")
        self._k += 1
        jp = torch.as_tensor(np.asarray(joint_pos, dtype=np.float32), device=self.device)
        if self._q_start is None and self._handover and "arm" in self._actions:
            self._q_start = jp[self._actions["arm"]["index"]].clone()
        for name in self._closed:
            if self._closed[name] is None:
                b = self._actions[name]["binary"]
                self._closed[name] = bool(jp[self._actions[name]["index"]].mean() < 0.5 * (b["open"] + b["close"]))
        steps = self._handover["steps"] if self._handover else 0
        if self._k == steps + 1 and steps > 0 and self._handover["fresh"]:
            # the policy starts as at an episode start
            self._history = {t["name"]: None for t in self.terms}
            self.last_action = torch.zeros(self.action_dim, dtype=torch.float32, device=self.device)
        obs_1d, obs_2d = self.observe(images, joint_pos, joint_vel)
        if self._k <= steps:
            self.phase = "handover"
            raw = self._handover_action(jp)
        else:
            self.phase = "policy"
            raw = (self.model(obs_1d, obs_2d) if self.cameras else self.model(obs_1d))[0]
        self.last_action = raw.clone()
        out = {"raw_action": raw.cpu().numpy(), "phase": self.phase}
        for name, a in self._actions.items():
            if a["binary"]:
                b = a["binary"]
                mean = float(raw[a["slice"]].mean())
                close_at = b["latch_open"] if b.get("latch_close") is None else b["latch_close"]
                if mean < -close_at:
                    self._closed[name] = True
                elif mean > b["latch_open"]:
                    self._closed[name] = False
                target = torch.full(
                    (len(a["names"]),), b["close"] if self._closed[name] else b["open"], device=self.device
                )
                out[f"{name}_closed"] = bool(self._closed[name])
            elif a["relative_step"] > 0.0:
                target = self._rel_target[name] + raw[a["slice"]].clamp(-1.0, 1.0) * a["relative_step"]
                target = torch.maximum(torch.minimum(target, a["clip"][:, 1]), a["clip"][:, 0])
                self._rel_target[name] = target.clone()
            else:
                target = raw[a["slice"]] * a["scale"] + a["offset"]
                target = torch.maximum(torch.minimum(target, a["clip"][:, 1]), a["clip"][:, 0])
            if name == "gripper" and self._shared_gripper:
                target = target.mean().expand_as(target).clone()
            out[f"{name}_targets"] = target.cpu().numpy()
            out[f"{name}_joint_names"] = a["names"]
        if self._profile is not None:
            if not all(np.isfinite(out[k]).all() for k in ("raw_action", "arm_targets", "gripper_targets")):
                raise ValueError("Non-finite policy output")
            q = jp[self._actions["arm"]["index"]].cpu().numpy()
            if self._first_command:
                self._profile.reset(q)
                self._first_command = False
            grip = out["gripper_targets"]
            if grip.shape != (2,) or np.any(grip < 0.0) or np.any(grip > np.float32(0.044)):
                raise ValueError("Invalid gripper carriage command")
            out["arm_goal"] = out["arm_targets"]
            out["arm_targets"] = self._profile.step(out["arm_goal"], q)
            self._faulted = False
        return out


class RateLimit:
    """The sim capped every joint's velocity (spec velocity_cap_per_joint_rad_s); the rig's
    firmware does not know that cap, so the loop advances its commanded target by at most
    cap x period per step, starting from the measured position, and never lets the target
    lead the measured position by more than ``lead`` (a blocked joint must not wind up)."""

    def __init__(self, caps, period: float, lead: float = 0.3):
        self.caps = np.array([float("inf") if c is None else float(c) for c in caps], dtype=np.float32)
        self.step = self.caps * period
        self.lead = lead
        self.applied = None

    def __call__(self, target: np.ndarray, measured: np.ndarray) -> np.ndarray:
        if self.applied is None:
            self.applied = measured.astype(np.float32).copy()
        self.applied = self.applied + np.clip(target - self.applied, -self.step, self.step)
        self.applied = np.clip(self.applied, measured - self.lead, measured + self.lead)
        return self.applied
