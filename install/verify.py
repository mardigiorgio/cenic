#!/usr/bin/env python
"""Verify that the environment runs this repository's code and nothing else.

Fails on the first check that does not hold:
  1. `newton` imports from newton-adaptive/ in this repository (not the upstream Newton that Isaac Lab pins)
     and exposes SolverMuJoCoAdaptive.
  2. SolverSAP and SolverSAPAdaptive load from sap_warp/ in this repository.
  3. `icf_warp` imports from icf_warp_adaptive/ in this repository and exposes SolverICF and SolverICFAdaptive.
  4. Isaac Lab and its Newton backend import from IsaacLab/ in this repository, with the --solver flag wired.
  5. The task assets are real files, not Git LFS pointers.
  6. The three patches in install/patches are applied to the installed packages.

Run with the repository's interpreter: `.venv/bin/python install/verify.py` (install/install.sh ends with it).
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import typing

ROOT = pathlib.Path(__file__).resolve().parents[1]


def fail(msg: str) -> typing.NoReturn:
    print(f"FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def inside(name: str, component: str) -> pathlib.Path:
    """Where the import system finds the package, which must lie under <repository>/<component>."""
    spec = importlib.util.find_spec(name)
    path = pathlib.Path(spec.origin or "").resolve() if spec else pathlib.Path()
    if spec is None or not path.is_relative_to(ROOT / component):
        fail(f"{name} resolves to {path if spec else 'nothing'}\n  expected a path under {ROOT / component}")
    return path


# 1. The Newton fork.
try:
    import newton
    import newton.solvers as solvers
except Exception as e:
    fail(f"could not import newton: {e!r}")
newton_path = inside("newton", "newton-adaptive")
if not hasattr(solvers, "SolverMuJoCoAdaptive"):
    fail(f"SolverMuJoCoAdaptive is missing from newton.solvers ({newton_path})")

# 2. The SAP solver. It has no installed package: the fork's shim (newton/_src/solvers/sap) puts sap_warp/ on
# sys.path, from SAP_WARP_PATH when that is set, and imports its top-level package `sim`.
if "SAP_WARP_PATH" in os.environ and pathlib.Path(os.environ["SAP_WARP_PATH"]).resolve() != ROOT / "sap_warp":
    fail(f"SAP_WARP_PATH points outside this repository: {os.environ['SAP_WARP_PATH']}")
try:
    from newton.solvers import SolverSAP, SolverSAPAdaptive  # noqa: F401
except Exception as e:
    fail(f"could not import the SAP solver through the fork's shim: {e!r}")
sap_path = pathlib.Path(next(iter(sys.modules["sim"].__path__))).resolve()
if not sap_path.is_relative_to(ROOT / "sap_warp"):
    fail(f"the SAP solver resolves to {sap_path}\n  expected a path under {ROOT / 'sap_warp'}")

# 3. The ICF solver. It has no installed package: the Isaac Lab Newton backend and part1 put its checkout on
# sys.path, from ICF_WARP_PATH when that is set.
icf_root = pathlib.Path(os.environ.get("ICF_WARP_PATH", str(ROOT / "icf_warp_adaptive"))).resolve()
if icf_root != ROOT / "icf_warp_adaptive":
    fail(f"ICF_WARP_PATH points outside this repository: {icf_root}")
sys.path.insert(0, str(icf_root))
try:
    from icf_warp import SolverICF, SolverICFAdaptive  # noqa: F401
except Exception as e:
    fail(f"could not import the ICF solver from {icf_root}: {e!r}")
inside("icf_warp", "icf_warp_adaptive")

# 4. Isaac Lab, its Newton backend, the tasks and the RL entry points.
try:
    import isaaclab  # noqa: F401
    import isaaclab_newton  # noqa: F401
except Exception as e:
    fail(f"Isaac Lab import failed: {e!r}\n  install/install.sh installs it with IsaacLab/isaaclab.sh -i.")
for name in ("isaaclab", "isaaclab_newton", "isaaclab_rl", "isaaclab_tasks"):
    inside(name, "IsaacLab")
train_backend = ROOT / "IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/backends/train_rsl_rl.py"
if "--solver" not in train_backend.read_text(encoding="utf-8"):
    fail(f"--solver flag not found in {train_backend}")

# 5. Assets.
rig_usd = ROOT / "IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/trossen_mug_lift/assets/usd/stationary_ai.usd"
if not rig_usd.is_file() or rig_usd.stat().st_size < 100_000:
    fail(f"{rig_usd} is missing or a Git LFS pointer.\n  Install git-lfs, then run `git lfs pull` in {ROOT}.")

# 6. Patches (install/patches); each leaves a marker comment in the file it changes.
import rsl_rl.algorithms.ppo as ppo

site = pathlib.Path(ppo.__file__).resolve().parents[2]
patched = {
    "rsl_rl_lcp.patch": (pathlib.Path(ppo.__file__), "Lipschitz-constrained policy"),
    "kit_usd_config_thread_limit.patch": (
        next(site.glob("isaacsim/extscache/omni.usd.config-*/omni/usd_config/extension.py"), None),
        "install/patches",
    ),
    "kit_simulation_app_thread_limit.patch": (
        site / "isaacsim/exts/isaacsim.simulation_app/isaacsim/simulation_app/simulation_app.py",
        "install/patches",
    ),
}
for name, (target, marker) in patched.items():
    if target is None or not target.is_file() or marker not in target.read_text(encoding="utf-8", errors="ignore"):
        fail(f"install/patches/{name} is not applied to {target}.\n  install/install.sh applies it.")

print(f"newton   : {newton.__version__} from {newton_path.parents[1]}")
print(f"sap      : SolverSAP + SolverSAPAdaptive from {sap_path.parent}")
print(f"icf      : SolverICF + SolverICFAdaptive from {icf_root}")
print(f"isaaclab : isaaclab, isaaclab_newton, isaaclab_rl, isaaclab_tasks from {ROOT / 'IsaacLab'}")
print(f"assets   : {rig_usd.name} is a real file ({rig_usd.stat().st_size // 1_000_000} MB)")
print("patches  : rsl_rl LCP penalty, Kit thread-limit (2)")
print("OK")
