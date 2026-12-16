# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Visual domain randomization for the RGB student, on a physics-replicated scene.

Isaac Lab's Replicator-based colour and texture terms refuse a scene with
``replicate_physics=True``. Every env here still owns real (non-instanced) USD
prims, so the randomization writes USD attributes directly:

* lights (global): the dome light's intensity and colour, a distant key light's
  intensity and direction;
* ground (global): the grid material's diffuse tint;
* tabletop (per env): the vendor material's constant diffuse colour;
* mug and tree (per env): ``primvars:displayColor`` on their visual meshes (no material bound);
* curtains (per env): the colour of the four backdrop walls the vision envs spawn;
* cameras (per env, once): a small pose jitter on the rig's camera prims;
* image (per env): brightness, contrast, per-channel gain, sub-pixel shift held
  for an episode, plus per-frame noise, applied to the normalized observation.

Kit must be running (the vision envs are Kit-first); the pxr import is local.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

import isaaclab.sim as sim_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import EventTermCfg, ObservationTermCfg


def _uniform(n: int, lo: float, hi: float) -> torch.Tensor:
    return torch.rand(n) * (hi - lo) + lo


def _ids(env, env_ids) -> list[int]:
    """Env indices as a list; startup-mode events pass None for every env."""
    return list(range(env.num_envs)) if env_ids is None else env_ids.tolist()


def _vec3(rng: tuple[float, float]) -> tuple[float, float, float]:
    v = _uniform(3, rng[0], rng[1])
    return (float(v[0]), float(v[1]), float(v[2]))


def _set_input(prim, name: str, value, type_name):
    """Write a shader/light ``inputs:*`` attribute, creating it when the schema left it unauthored."""
    attr = prim.GetAttribute(name)
    if not attr:
        attr = prim.CreateAttribute(name, type_name)
    attr.Set(value)


# ------------------------------------------------------------------------------------- lights


def randomize_lights(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    dome_prim: str = "/World/light",
    dome_intensity: tuple[float, float] = (1500.0, 6000.0),
    dome_color: tuple[float, float] = (0.6, 1.0),
    key_prim: str = "/World/keylight",
    key_intensity: tuple[float, float] = (0.0, 3000.0),
    key_elevation_deg: tuple[float, float] = (25.0, 85.0),
    key_azimuth_deg: tuple[float, float] = (0.0, 360.0),
):
    """Global lighting: dome intensity/colour, key light intensity and direction."""
    from pxr import Gf, Sdf, UsdGeom

    stage = sim_utils.get_current_stage()
    dome = stage.GetPrimAtPath(dome_prim)
    if dome.IsValid():
        _set_input(dome, "inputs:intensity", float(_uniform(1, *dome_intensity)), Sdf.ValueTypeNames.Float)
        _set_input(dome, "inputs:color", Gf.Vec3f(*_vec3(dome_color)), Sdf.ValueTypeNames.Color3f)
    key = stage.GetPrimAtPath(key_prim)
    if key.IsValid():
        _set_input(key, "inputs:intensity", float(_uniform(1, *key_intensity)), Sdf.ValueTypeNames.Float)
        _set_input(key, "inputs:color", Gf.Vec3f(*_vec3(dome_color)), Sdf.ValueTypeNames.Color3f)
        el = math.radians(float(_uniform(1, *key_elevation_deg)))
        az = math.radians(float(_uniform(1, *key_azimuth_deg)))
        # A distant light shines along its local -Z; aim -Z at the direction the light travels.
        travel = Gf.Vec3d(-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el))
        rot = Gf.Rotation(Gf.Vec3d(0.0, 0.0, -1.0), travel)
        xf = UsdGeom.Xformable(key)
        orient = next((op for op in xf.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeOrient), None)
        if orient is None:
            orient = xf.AddOrientOp()
        q = rot.GetQuat()
        if orient.GetPrecision() == UsdGeom.XformOp.PrecisionFloat:
            orient.Set(Gf.Quatf(q.GetReal(), Gf.Vec3f(q.GetImaginary())))
        else:
            orient.Set(Gf.Quatd(q))


# ------------------------------------------------------------------------------------- ground


def randomize_ground_tint(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    shader_prim: str = "/World/GroundPlane/Looks/theGrid/Shader",
    tint: tuple[float, float] = (0.2, 1.0),
):
    """Global ground colour: the grid material's diffuse tint."""
    from pxr import Gf, Sdf

    prim = sim_utils.get_current_stage().GetPrimAtPath(shader_prim)
    if prim.IsValid():
        _set_input(prim, "inputs:diffuse_tint", Gf.Vec3f(*_vec3(tint)), Sdf.ValueTypeNames.Color3f)


# ------------------------------------------------------------------------- per-env colours


class randomize_display_color(ManagerTermBase):
    """Per-env colour of an asset with no bound material (the mug, the tree) through
    ``primvars:displayColor`` on the visual meshes under ``<env>/<asset_name>/visuals``."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        from pxr import Usd, UsdGeom

        stage = sim_utils.get_current_stage()
        asset = cfg.params.get("asset_name", "Object")
        self._meshes: list[list] = []
        for i in range(env.num_envs):
            root = stage.GetPrimAtPath(f"{env.scene.env_ns}/env_{i}/{asset}/visuals")
            meshes = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)] if root.IsValid() else []
            self._meshes.append(meshes)
        if not self._meshes[0]:
            raise RuntimeError(
                f"randomize_display_color: no visual meshes under {env.scene.env_ns}/env_0/{asset}/visuals"
            )

    def __call__(self, env, env_ids, asset_name: str = "Object", color: tuple[float, float] = (0.45, 1.0)):
        from pxr import Gf, Sdf, UsdGeom, Vt

        for i in _ids(env, env_ids):
            c = Vt.Vec3fArray([Gf.Vec3f(*_vec3(color))])
            for mesh in self._meshes[i]:
                pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray)
                pv.Set(c)


class rebind_preview_surface(ManagerTermBase):
    """Startup: give every visual mesh under the listed prims (relative to the env, regex
    on the mesh path) a fresh per-env ``UsdPreviewSurface`` material at
    ``<env>/<material_rel>`` so its colour can be randomized like the curtains'. Needed
    where the vendor material is a textured MDL (the arm's anodized aluminium) whose
    diffuse input the texture overrides."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        import re

        from pxr import Sdf, Usd, UsdGeom, UsdShade

        stage = sim_utils.get_current_stage()
        material_rel = cfg.params.get("material_rel", "Robot/Looks/arm_dr")
        pattern = re.compile(cfg.params.get("mesh_regex", r"/Robot/follower_(left|right)_[^/]*/visuals/"))
        color = cfg.params.get("initial_color", (0.05, 0.05, 0.05))
        self._bound = 0
        for i in range(env.num_envs):
            base = f"{env.scene.env_ns}/env_{i}"
            mat_path = Sdf.Path(f"{base}/{material_rel}")
            material = UsdShade.Material.Define(stage, mat_path)
            shader = UsdShade.Shader.Define(stage, mat_path.AppendChild("Shader"))
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(tuple(color))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.1)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            root = stage.GetPrimAtPath(base)
            for prim in Usd.PrimRange(root):
                if prim.IsA(UsdGeom.Mesh) and pattern.search(str(prim.GetPath())):
                    UsdShade.MaterialBindingAPI.Apply(prim)
                    UsdShade.MaterialBindingAPI(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)
                    self._bound += 1
        if self._bound == 0:
            raise RuntimeError(f"rebind_preview_surface: no visual meshes matched {pattern.pattern}")

    def __call__(self, env, env_ids, material_rel: str = "", mesh_regex: str = "", initial_color=None):
        pass


class randomize_shader_color(ManagerTermBase):
    """Per-env colour of spawned visual geometry (the curtain walls) through the first
    shader under each listed prim, relative to the env (``inputs:diffuseColor`` for a
    PreviewSurface)."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        from pxr import Usd, UsdShade

        stage = sim_utils.get_current_stage()
        rels = cfg.params.get("prim_rels", ())
        self._shaders: list[list] = []
        for i in range(env.num_envs):
            found = []
            for rel in rels:
                root = stage.GetPrimAtPath(f"{env.scene.env_ns}/env_{i}/{rel}")
                sh = next((p for p in Usd.PrimRange(root) if p.IsA(UsdShade.Shader)), None) if root.IsValid() else None
                if sh is None:
                    raise RuntimeError(f"randomize_shader_color: no shader under {env.scene.env_ns}/env_{i}/{rel}")
                found.append(sh)
            self._shaders.append(found)

    def __call__(
        self,
        env,
        env_ids,
        prim_rels: tuple[str, ...] = (),
        input_name: str = "inputs:diffuseColor",
        color: tuple[float, float] = (0.05, 1.0),
        shared: bool = True,
    ):
        from pxr import Gf, Sdf

        for i in _ids(env, env_ids):
            c = _vec3(color)
            for sh in self._shaders[i]:
                _set_input(sh, input_name, Gf.Vec3f(*(c if shared else _vec3(color))), Sdf.ValueTypeNames.Color3f)


def hold_joints_where_placed(env: ManagerBasedEnv, env_ids, asset_cfg: SceneEntityCfg):
    """Pin an articulation's position targets to its current joint positions for the
    selected joints. The parked second arm has no action term, so its PD targets would
    otherwise stay at their initial zeros and drive it from the park pose to the
    straight-ahead default (Marco, 2026-09-09: "the arm is in the default pos"). Runs
    at reset, after the placement offset, so the arm holds exactly where it was put.
    """
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    pos = asset.data.joint_pos
    pos = pos.torch if hasattr(pos, "torch") else pos
    asset.set_joint_position_target(pos[env_ids][:, ids], joint_ids=ids, env_ids=env_ids)


# --------------------------------------------------------------------------- camera jitter


def jitter_camera_pose(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    cameras: tuple[str, ...] = (),
    pos_m: float = 0.005,
    rot_deg: float = 2.0,
):
    """Per-env, once: add a small random offset to each rig camera prim's authored pose.

    ``cameras`` lists prim paths relative to the env's Robot (the RIG_CAMERA_PRIMS values).
    """
    from pxr import Gf, UsdGeom

    stage = sim_utils.get_current_stage()
    for i in _ids(env, env_ids):
        for rel in cameras:
            prim = stage.GetPrimAtPath(f"{env.scene.env_ns}/env_{i}/Robot/{rel}")
            if not prim.IsValid():
                raise RuntimeError(f"jitter_camera_pose: camera prim not found: env_{i}/Robot/{rel}")
            xf = UsdGeom.Xformable(prim)
            ops = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
            t_op = ops.get(UsdGeom.XformOp.TypeTranslate)
            o_op = ops.get(UsdGeom.XformOp.TypeOrient)
            if t_op is not None:
                d = _uniform(3, -pos_m, pos_m)
                t = t_op.Get()
                t_op.Set(type(t)(t[0] + float(d[0]), t[1] + float(d[1]), t[2] + float(d[2])))
            if o_op is not None:
                axis = torch.randn(3)
                axis = axis / axis.norm()
                ang = float(_uniform(1, -rot_deg, rot_deg))
                dq = Gf.Rotation(Gf.Vec3d(float(axis[0]), float(axis[1]), float(axis[2])), ang).GetQuat()
                q = o_op.Get()
                qd = Gf.Quatd(q.GetReal(), Gf.Vec3d(q.GetImaginary())) * dq
                if o_op.GetPrecision() == UsdGeom.XformOp.PrecisionFloat:
                    o_op.Set(Gf.Quatf(qd.GetReal(), Gf.Vec3f(qd.GetImaginary())))
                else:
                    o_op.Set(qd)


# ------------------------------------------------------------------------ gradient walls

from collections.abc import Callable  # noqa: E402

from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg  # noqa: E402
from isaaclab.sim.utils import clone, create_prim  # noqa: E402
from isaaclab.utils.configclass import configclass  # noqa: E402


@clone
def spawn_gradient_wall(prim_path: str, cfg, translation=None, orientation=None):
    """A vertical wall that is a subdivided quad mesh coloured per vertex, so its colour can
    vary across its face (a gradient plus low-frequency blotches, re-drawn per env at reset
    by ``randomize_wall_gradient``). A flat one-colour wall is a cue no real curtain gives.
    The plane spans the wall's longer horizontal side and its height; no material is bound,
    the renderer shows the ``displayColor`` primvar."""
    from pxr import Gf, UsdGeom, Vt

    stage = sim_utils.get_current_stage()
    if stage.GetPrimAtPath(prim_path).IsValid():
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")
    create_prim(prim_path, prim_type="Xform", translation=translation, orientation=orientation, stage=stage)
    sx, sy, sz = cfg.size
    along_y = sy >= sx
    length = sy if along_y else sx
    cols, rows = cfg.cols, cfg.rows
    points = []
    for j in range(rows + 1):
        v = -sz / 2 + sz * j / rows
        for i in range(cols + 1):
            u = -length / 2 + length * i / cols
            points.append(Gf.Vec3f(0.0, u, v) if along_y else Gf.Vec3f(u, 0.0, v))
    counts, indices = [], []
    for j in range(rows):
        for i in range(cols):
            a = j * (cols + 1) + i
            counts.append(4)
            indices.extend([a, a + 1, a + cols + 2, a + cols + 1])
    mesh = UsdGeom.Mesh.Define(stage, prim_path + "/geometry/mesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(Vt.Vec3fArray(points)))
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray([Gf.Vec3f(0.5, 0.5, 0.5)] * len(points)))
    return stage.GetPrimAtPath(prim_path)


@configclass
class GradientWallCfg(SpawnerCfg):
    """Configuration for :func:`spawn_gradient_wall`."""

    func: Callable = spawn_gradient_wall
    size: tuple[float, float, float] = (1.0, 0.02, 2.0)
    cols: int = 16
    rows: int = 8


def randomize_wall_gradient(
    env: ManagerBasedEnv,
    env_ids,
    prim_rels: tuple[str, ...] = (),
    color: tuple[float, float] = (0.0, 0.12),
    noise: float = 0.04,
):
    """Re-colour each wall's vertices: a vertical gradient between two colours drawn per
    env (shared by the env's walls, so the backdrop reads as one cloth) plus a smooth
    blotch field drawn per wall, a coarse random grid bilinearly stretched over the mesh.
    Values are clamped to [0, 1]."""
    from pxr import Gf, UsdGeom, Vt

    stage = sim_utils.get_current_stage()
    for i in _ids(env, env_ids):
        c_bottom, c_top = _vec3(color), _vec3(color)
        for rel in prim_rels:
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"{env.scene.env_ns}/env_{i}/{rel}/geometry/mesh"))
            if not mesh:
                continue
            spawn = getattr(env.scene.cfg, rel).spawn
            cols, rows = spawn.cols, spawn.rows
            coarse = (torch.rand(1, 1, 3, 4) * 2 - 1) * noise
            field = F.interpolate(coarse, size=(rows + 1, cols + 1), mode="bilinear", align_corners=True)[0, 0]
            t = torch.linspace(0.0, 1.0, rows + 1).unsqueeze(1)
            base = (1 - t) * torch.tensor(c_bottom) + t * torch.tensor(c_top)  # (rows+1, 3)
            rgb = (base.unsqueeze(1) + field.unsqueeze(-1)).clamp(0.0, 1.0)  # (rows+1, cols+1, 3)
            flat = rgb.reshape(-1, 3).tolist()
            mesh.GetDisplayColorPrimvar().Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in flat]))


# ------------------------------------------------------------------------ per-step re-draws


class redraw_block(ManagerTermBase):
    """Every control step, run the per-env visual event terms named in ``terms`` again for
    the next block of ``envs_per_step`` envs (round robin), on top of their own reset-time
    draws: the backdrop, the tabletop, the mug and the arm keep changing within an episode
    (Marco, 2026-09-11: nothing the cameras see may hold still). The block bounds the USD
    writes per step; with 256 envs and 32 per step every env re-draws every 8 steps."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._cursor = 0

    def __call__(self, env: ManagerBasedEnv, env_ids, terms: tuple[str, ...] = (), envs_per_step: int = 32):
        n = env.num_envs
        k = min(int(envs_per_step), n)
        ids = torch.arange(self._cursor, self._cursor + k, device=env.device) % n
        self._cursor = (self._cursor + k) % n
        for name in terms:
            try:
                term = env.event_manager.get_term_cfg(name)
            except ValueError:
                continue
            term.func(env, ids, **term.params)


# ------------------------------------------------------------------------ the table view

# The student's image size, and the normalized (x0, y0, x1, y1) box each fixed rig
# camera keeps: the slab the mug and the gripper pushing it can occupy, from the
# gripper's pushing position short of the spawn square to the table's far edge, a band
# of the width around the slide lane for the top-down camera, the full width and the
# frame's whole lower half for the low one (scripts/probes/probe_table_crop.py projects
# those regions through the vendor's calibrated camera prims and checks these). The camera
# renders larger than OUT_W x OUT_H; only the box is kept, so what lies beyond the
# table does not reach the policy, in sim or on the rig (the deploy runtime crops the
# D405's 640 x 480 frame by the same fractions). A camera without a box keeps its frame.
# S2R_STUDENT_RES=WxH picks the student's input size (the cameras render RENDER_SCALE x it).
# 128 x 96 at a 2x render: 1.6x finer sampling of the mug than 80 x 60 in both axes; a 4x
# render at this size (512 tiles of 320 x 240) is past what the tiled renderer allocates.
OUT_W, OUT_H = (int(v) for v in os.environ.get("S2R_STUDENT_RES", "128x96").lower().split("x"))
TABLE_CROP = {
    "cam_high": (0.2731, 0.3929, 0.7373, 0.8748),  # the tabletop lane, far rail to near edge
    "cam_low": (0.0000, 0.3359, 1.0000, 1.0000),  # the mug's slab down to the frame's bottom edge
}


def box_px(box, w: int, h: int) -> tuple[int, int, int, int]:
    """Pixel bounds of a normalized box in a w x h frame (the deploy runtime's twin)."""
    return (int(round(box[0] * w)), int(round(box[1] * h)), int(round(box[2] * w)), int(round(box[3] * h)))


def table_view(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, data_type: str = "rgb") -> torch.Tensor:
    """The camera's raw frames cropped to their table box, area-resized to OUT_H x OUT_W,
    scaled to [0, 1], per-channel mean removed: (N, 3, OUT_H, OUT_W). The mean is taken
    over the crop, never over the frame, so what lies outside the table cannot shift it."""
    frames = env.scene.sensors[sensor_cfg.name].data.output[data_type]  # (N, H, W, C) uint8
    n, h, w = frames.shape[:3]
    x0, y0, x1, y1 = box_px(TABLE_CROP.get(sensor_cfg.name, (0.0, 0.0, 1.0, 1.0)), w, h)
    crop = frames[:, y0:y1, x0:x1, :3].permute(0, 3, 1, 2).float()
    img = F.interpolate(crop, size=(OUT_H, OUT_W), mode="area") / 255.0
    return img - img.mean(dim=(2, 3), keepdim=True)


# ------------------------------------------------------------------------ image augmentation


class image_augmented(ManagerTermBase):
    """The table view with per-env photometric and geometric augmentation.

    ``table_view`` returns RGB scaled to [0, 1] and mean-subtracted per image, so values
    are centred on zero; the augmentation works in that domain: contrast scales about
    zero, the per-channel gain multiplies, brightness adds an offset, the sub-pixel shift
    resamples with border padding, noise is additive. Gain, contrast, brightness and
    shift are drawn per env and held for the episode (a camera's response does not
    change frame to frame); noise is drawn per frame. Output is (N, 3, OUT_H, OUT_W),
    not clamped (the input domain has no fixed bounds).
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        self._gain = torch.ones(n, 3, 1, 1, device=dev)
        self._contrast = torch.ones(n, 1, 1, 1, device=dev)
        self._bright = torch.zeros(n, 1, 1, 1, device=dev)
        self._shift = torch.zeros(n, 2, device=dev)
        self.reset(torch.arange(n, device=dev))

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self._env.device)
        p = self.cfg.params
        m = len(env_ids)
        dev = self._env.device
        self._gain[env_ids] = 1.0 + (torch.rand(m, 3, 1, 1, device=dev) * 2 - 1) * p.get("color_gain", 0.15)
        self._contrast[env_ids] = 1.0 + (torch.rand(m, 1, 1, 1, device=dev) * 2 - 1) * p.get("contrast", 0.25)
        self._bright[env_ids] = (torch.rand(m, 1, 1, 1, device=dev) * 2 - 1) * p.get("brightness", 0.2)
        self._shift[env_ids] = (torch.rand(m, 2, device=dev) * 2 - 1) * p.get("shift_px", 2.0)

    def __call__(
        self,
        env: ManagerBasedEnv,
        sensor_cfg: SceneEntityCfg,
        data_type: str = "rgb",
        color_gain: float = 0.15,
        contrast: float = 0.25,
        brightness: float = 0.2,
        shift_px: float = 2.0,
        noise_std: float = 0.02,
    ) -> torch.Tensor:
        img = table_view(env, sensor_cfg, data_type)  # (N, 3, OUT_H, OUT_W), zero-mean
        n, _, h, w = img.shape
        self.reset(None)  # every frame its own draw (Marco, 2026-09-11: nothing holds within an episode)
        out = img * self._contrast * self._gain + self._bright
        if shift_px > 0:
            theta = torch.zeros(n, 2, 3, device=img.device, dtype=img.dtype)
            theta[:, 0, 0] = 1.0
            theta[:, 1, 1] = 1.0
            theta[:, 0, 2] = self._shift[:, 0] * 2.0 / w
            theta[:, 1, 2] = self._shift[:, 1] * 2.0 / h
            grid = F.affine_grid(theta, (n, 3, h, w), align_corners=False)
            out = F.grid_sample(out, grid, mode="bilinear", padding_mode="border", align_corners=False)
        if noise_std > 0:
            out = out + torch.randn_like(out) * noise_std
        return out


def image_zero(
    env,
    sensor_cfg: SceneEntityCfg,
    data_type: str = "rgb",
    color_gain: float = 0.15,
    contrast: float = 0.25,
    brightness: float = 0.2,
    shift_px: float = 2.0,
    noise_std: float = 0.02,
) -> torch.Tensor:
    """The camera term's shape with every pixel zero: the blind-student test. A policy
    whose success does not collapse with this in place never used its cameras."""
    return torch.zeros_like(table_view(env, sensor_cfg, data_type))
