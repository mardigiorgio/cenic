# SPDX-License-Identifier: BSD-3-Clause
"""Build Trossen collision assets from the TRI lbm_eval_models 1.1.0 release.

Usage: python assets/build.py /path/to/lbm_eval_models-1.1.0-py3-none-any.whl
The committed USDA files are sufficient for simulation. No network access at training time.
"""

import argparse
import hashlib
import itertools
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

SHA256 = "97d61eb617d2d409d7c5873824ff79d26f6dd1a5532e428d4d320fac15c2957d"
ASSETS = {
    "kiwi": ("fake_ripe_kiwi", (0.43, 0.25, 0.08)),
    "apple": ("fake_red_sweet_crispin_apple", (0.86, 0.06, 0.04)),
    "board": ("oxo_plastic_cutting_board", (0.84, 0.84, 0.80)),
    "fork": ("cambridge_jubilee_stainless_plastic_blue_fork", (0.04, 0.24, 0.93)),
    "spoon": ("cambridge_jubilee_stainless_plastic_blue_dinner_spoon", (0.04, 0.24, 0.93)),
    "blue_bin": ("container_amuse_body_large_blue", (0.07, 0.46, 0.90)),
    "red_bin": ("container_amuse_body_large_red", (0.92, 0.08, 0.05)),
}


def mesh_parts(name, blob):
    """Preserve TRI coordinates. Partition the cutlery by tetrahedra before hulling."""
    fields = blob.decode("ascii").split("POINTS ")[1].split()
    n = int(fields[0])
    points = np.asarray(fields[2 : 2 + 3 * n], dtype=float).reshape(n, 3)
    if name not in {"fork", "spoon"}:
        yield "body", points
        return
    cells = fields[2 + 3 * n :]
    assert cells[0] == "CELLS"
    indices = np.asarray(cells[3 : 3 + int(cells[2])], dtype=int).reshape(-1, 5)
    assert (indices[:, 0] == 4).all()
    tet = indices[:, 1:]
    x, y, _ = points[tet].mean(axis=1).T
    head = x < -0.08
    handle = x >= -0.06
    yield "handle", points[np.unique(tet[handle])]
    yield "neck", points[np.unique(tet[~handle & ~head])]
    if name == "fork":
        # Stop before the four tines join at the shoulder.
        tines = x < -0.120
        yield "shoulder", points[np.unique(tet[head & ~tines])]
        sections = np.digitize(y, [-0.0072, 0.0, 0.0072])
        for j in range(4):
            yield f"tine_{j}", points[np.unique(tet[tines & (sections == j)])]
    else:
        sections = np.digitize(x, [-0.13, -0.105]) * 2 + (y > 0)
        for j in range(6):
            yield f"cup_{j}", points[np.unique(tet[head & (sections == j)])]


def shapes(archive, link, name):
    for i, col in enumerate(link.findall("collision")):
        pos = np.fromstring(col.findtext("pose"), sep=" ")
        rot = Rotation.from_euler("xyz", pos[3:])
        box = col.find("geometry/box")
        if box is not None:
            half = np.fromstring(box.findtext("size"), sep=" ") / 2
            vertices = half * np.array(list(itertools.product((-1, 1), repeat=3)))
            yield f"wall_{i}", rot.apply(vertices) + pos[:3]
        else:
            path = col.findtext("geometry/mesh/uri").removeprefix("package://")
            if name == "fork":
                # The low-resolution tetrahedra bridge all three gaps, even
                # at the tips. TRI also ships a resolved mesh in the same frame.
                path = path.replace("_low.vtk", "_medium.vtk")
            scale = np.fromstring(col.findtext("geometry/mesh/scale", "1 1 1"), sep=" ")
            for part, vertices in mesh_parts(name, archive.read(path)):
                yield part, rot.apply(vertices * scale) + pos[:3]


def write_hull(stage, path, xyz, color):
    hull = ConvexHull(xyz)
    faces = hull.simplices.copy()
    a, b, c = xyz[faces].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    unique, remap = np.unique(faces.ravel(), return_inverse=True)
    shape = UsdGeom.Mesh.Define(stage, path)
    shape.CreateSubdivisionSchemeAttr("none")
    shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz[unique].astype(np.float32)))
    if len(unique) > 64:
        # The default Newton importer subsamples to 64 vertices. On these
        # slender handles it can cut more than 2 mm from the gripping faces.
        shape.GetPrim().CreateAttribute("newton:maxHullVertices", Sdf.ValueTypeNames.Int).Set(len(unique))
    shape.CreateFaceVertexCountsAttr([3] * len(faces))
    shape.CreateFaceVertexIndicesAttr(remap.tolist())
    shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("convexHull")


def build(archive, output, name, model, color):
    sdf = next(file for file in archive.namelist() if file.endswith("/" + model + ".sdf"))
    link = ET.fromstring(archive.read(sdf)).find("model/link")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    prim = UsdGeom.Xform.Define(stage, "/Item").GetPrim()
    stage.SetDefaultPrim(prim)
    prim.SetDocumentation(f"Derived from {sdf} in TRI lbm_eval_models 1.1.0. See assets/build.py and LICENSE files.")
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    inertial = link.find("inertial")
    mass.CreateMassAttr(float(inertial.findtext("mass")))
    pose = np.fromstring(inertial.findtext("pose"), sep=" ")
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*pose[:3].tolist()))
    tensor = np.array([[float(inertial.findtext("inertia/i" + "".join(sorted((i, j))))) for i in "xyz"] for j in "xyz"])
    eig, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    q = (Rotation.from_euler("xyz", pose[3:]) * Rotation.from_matrix(axes)).as_quat()
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*eig.tolist()))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3].tolist())))
    for part, points in shapes(archive, link, name):
        steel = name in {"fork", "spoon"} and part != "handle"
        write_hull(stage, f"/Item/collisions_{part}/mesh", points, (0.59, 0.62, 0.65) if steel else color)
    stage.GetRootLayer().Export(str(output / f"{name}.usda"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    with args.wheel.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != SHA256:
            parser.error("Use the official 1.1.0 lbm_eval_models wheel")
    args.output.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(args.wheel) as archive:
        for name, (model, color) in ASSETS.items():
            build(archive, args.output, name, model, color)
        for license_name in ("LICENSE-MIT", "LICENSE-APACHE"):
            (args.output / license_name).write_bytes(archive.read("lbm_eval_models/" + license_name))
