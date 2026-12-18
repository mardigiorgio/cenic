# SPDX-License-Identifier: BSD-3-Clause
"""Check that Newton's imported collision hulls still enclose the authored TRI surfaces."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from pxr import Usd, UsdGeom

from .common import ASSETS


def outside_distance(points, hull):
    """Largest positive distance to a hull's supporting planes in metres."""
    planes = ConvexHull(hull).equations
    return float(np.max(points @ planes[:, :3].T + planes[:, 3], initial=0))


def check_geometry(scene):
    """Check one copy of each replicated LBM collider, including its local transform."""
    from isaaclab_newton.physics import NewtonManager

    model = NewtonManager.get_model()
    idx = {label.split("/env_0/")[1]: i for i, label in enumerate(model.shape_label) if "/env_0/" in label}
    scale = model.shape_scale.numpy()
    transforms = model.shape_transform.numpy()
    fingerprint = hashlib.sha256()
    count = 0
    error = 0
    for name, body in sorted(scene.rigid_objects.items()):
        cfg = body.cfg
        spawn = cfg.spawn
        path = getattr(spawn, "usd_path", None)
        if not path or Path(path).resolve().parent != ASSETS:
            continue
        stage = Usd.Stage.Open(path)
        prim_name = cfg.prim_path.rsplit("/", 1)[-1]
        fingerprint.update(name.encode("utf-8"))
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            part = str(prim.GetPath().MakeRelativePath(stage.GetDefaultPrim().GetPath()))
            label = f"{prim_name}/{part}"
            i = idx[label]
            vertices = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            xform = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            authored = vertices @ xform[:3, :3] + xform[3, :3]
            pose = transforms[i]
            imported = Rotation.from_quat(pose[3:]).apply(model.shape_source[i].vertices * scale[i]) + pose[:3]
            distance = max(outside_distance(authored, imported), outside_distance(imported, authored))
            if distance > 1e-5:
                raise ValueError(f"Newton hull differs from {label} by at least {distance * 1000:.4f} mm")
            error = max(distance, error)
            count += 1
            fingerprint.update(label.encode("utf-8"))
            fingerprint.update(authored.tobytes())
    if not count:
        raise ValueError("No LBM collision hulls found")
    return {"hulls": count, "max_plane_error_m": error, "geometry_sha256": fingerprint.hexdigest()}
