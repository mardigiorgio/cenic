#!/usr/bin/env python
"""Verify the icra2027 platform is wired correctly.

Asserts, in order:
  1. `import newton` resolves to the custom fork checkout (newton-adaptive),
     NOT Isaac Lab's stock git-pinned upstream Newton.
  2. The adaptive solver SolverMuJoCoAdaptive is importable from newton.solvers.
  3. Isaac Lab + its Newton backend extension import.
  4. The IsaacLab clone carries the newton_adaptive_ui Kit extension and the
     --solver CLI flag (both live in the fork's develop branch, not here).

Warns (does not fail) when the SAP solver variants are unavailable, since a
MuJoCo-only install without the sap_warp clone is still valid.

Exit 0 on success, 1 on the first failed assertion (with a diagnostic).
Run with the platform venv active, e.g.  `uv run python install/verify.py`
(install/install.sh runs it as its final step).
"""
from __future__ import annotations

import os
import pathlib
import sys
import typing


def fail(msg: str) -> typing.NoReturn:
    print(f"FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def warn(msg: str) -> None:
    print(f"WARN: {msg}", file=sys.stderr)


# 1. The Newton fork is the active import path (overrides Isaac Lab's pin).
try:
    import newton
except Exception as e:  # pragma: no cover
    fail(f"could not import newton: {e!r}")

newton_path = getattr(newton, "__file__", "") or ""
if "newton-adaptive" not in newton_path:
    fail(
        "the custom Newton fork is NOT active.\n"
        f"  newton resolves to: {newton_path}\n"
        "  expected a path under .../newton-adaptive/ (the adaptive fork).\n"
        "  Isaac Lab's stock pinned Newton is shadowing the fork -- re-run\n"
        "  `uv sync --inexact --locked` so the editable fork is installed last and wins."
    )

# 2. The adaptive solver is present in the fork.
try:
    import newton.solvers as solvers
except Exception as e:
    fail(f"could not import newton.solvers: {e!r}")

if not hasattr(solvers, "SolverMuJoCoAdaptive"):
    fail(
        "SolverMuJoCoAdaptive is missing from newton.solvers -- this Newton\n"
        f"  build ({newton_path}) is not the adaptive fork, or it is out of date."
    )

# 2b. SAP variants (warn-only: valid installs may omit the sap_warp clone).
try:  # the lazy export raises the shim's ImportError when the checkout is missing
    sap_ok = getattr(solvers, "SolverSAP", None) is not None and getattr(solvers, "SolverSAPAdaptive", None) is not None
except Exception:
    sap_ok = False
if not sap_ok:
    warn(
        "SolverSAP / SolverSAPAdaptive unavailable -- the sap_warp clone is\n"
        "  missing or broken (the fork degrades them to None). Clone\n"
        "  https://github.com/mardigiorgio/sap_warp.git next to this repo, or\n"
        "  export SAP_WARP_PATH, to enable the sap / sap-adaptive variants."
    )

# 2c. The ICF solver (the paper's contact solver, --solver icf / icf-adaptive):
# a sibling checkout put on sys.path the same way the IsaacLab Newton backend
# does it (ICF_WARP_PATH overrides the sibling layout).
icf_root = pathlib.Path(os.environ.get("ICF_WARP_PATH", str(pathlib.Path(__file__).resolve().parents[2] / "icf_warp_adaptive")))
if not (icf_root / "icf_warp").is_dir():
    fail(
        f"icf_warp_adaptive checkout not found: {icf_root} has no icf_warp package.\n"
        "  Clone https://github.com/mardigiorgio/icf_warp_adaptive.git (branch\n"
        "  perf/contact-solve) next to this repo, or export ICF_WARP_PATH."
    )
if str(icf_root) not in sys.path:
    sys.path.insert(0, str(icf_root))
try:
    from icf_warp import SolverICF, SolverICFAdaptive  # noqa: F401
except Exception as e:
    fail(f"could not import the ICF solver from {icf_root}: {e!r}")

# 3. Isaac Lab + its Newton backend extension import.
try:
    import isaaclab  # noqa: F401
    import isaaclab_newton  # noqa: F401
except Exception as e:
    fail(
        f"Isaac Lab import failed: {e!r}\n"
        "  Run `<IsaacLab>/isaaclab.sh -i` against this venv\n"
        "  (install/install.sh does this as its Isaac Lab step)."
    )

# 4. The IsaacLab clone carries the fork-side deliverables.
# isaaclab.__file__ = <IsaacLab>/source/isaaclab/isaaclab/__init__.py -> repo root is parents[3].
isaaclab_root = pathlib.Path(isaaclab.__file__).resolve().parents[3]
ui_ext = isaaclab_root / "source" / "newton_adaptive_ui"
if not ui_ext.is_dir():
    fail(
        f"newton_adaptive_ui extension not found at {ui_ext}.\n"
        "  The IsaacLab clone is not the fork's develop branch (the adaptive\n"
        "  GUI toggle ships there): `git -C <IsaacLab> checkout develop`."
    )
train_backend = isaaclab_root / "source" / "isaaclab_rl" / "isaaclab_rl" / "entrypoints" / "backends" / "train_rsl_rl.py"
if not train_backend.is_file() or "--solver" not in train_backend.read_text(encoding="utf-8", errors="ignore"):
    fail(
        f"--solver CLI wiring not found at {train_backend}.\n"
        "  The IsaacLab clone predates (or lost) the solver flag --\n"
        "  update the fork's develop branch."
    )

# 5. The LFS assets are real files, not pointers (a clone without git-lfs
# holds ~130-byte pointer files and every scene fails to load).
rig_usd = isaaclab_root / "source/isaaclab_tasks/isaaclab_tasks/contrib/trossen_mug_lift/assets/usd/stationary_ai.usd"
if not rig_usd.is_file() or rig_usd.stat().st_size < 100_000:
    fail(
        f"Trossen rig USD missing or an LFS pointer: {rig_usd}\n"
        "  Install git-lfs, then `git -C <IsaacLab> lfs pull`."
    )

# 6. rsl_rl carries the LCP gradient penalty patch (install/patches/rsl_rl_lcp.patch).
import rsl_rl.algorithms.ppo as _ppo

if "Lipschitz-constrained policy" not in pathlib.Path(_ppo.__file__).read_text(encoding="utf-8", errors="ignore"):
    fail(
        "rsl_rl PPO lacks the LCP gradient-penalty patch.\n"
        "  Apply install/patches/rsl_rl_lcp.patch to the venv's rsl_rl (install.sh does this)."
    )

# 7. Kit's thread-limit setters carry the caller-wins patch (install/patches/kit_*.patch).
site = pathlib.Path(_ppo.__file__).resolve().parents[2]
kit_files = [
    next(site.glob("isaacsim/extscache/omni.usd.config-*/omni/usd_config/extension.py"), None),
    site / "isaacsim/exts/isaacsim.simulation_app/isaacsim/simulation_app/simulation_app.py",
]
for kf in kit_files:
    if kf is None or not kf.is_file() or "icra2027 patch" not in kf.read_text(encoding="utf-8", errors="ignore"):
        fail(
            f"Kit thread-limit patch missing in {kf}.\n"
            "  Apply install/patches/kit_usd_config_thread_limit.patch and\n"
            "  kit_simulation_app_thread_limit.patch (install.sh does this)."
        )

print(f"newton   : {newton.__version__}  (fork active, SolverMuJoCoAdaptive present)")
print(f"           {newton_path}")
print(f"sap      : {'ok  (SolverSAP + SolverSAPAdaptive)' if sap_ok else 'DISABLED (see warning above)'}")
print(f"icf      : ok  (SolverICF + SolverICFAdaptive from {icf_root})")
print("isaaclab : ok  (isaaclab + isaaclab_newton import, newton_adaptive_ui + --solver present)")
print(f"assets   : ok  (Trossen rig USD is a real file, {rig_usd.stat().st_size // 1_000_000} MB)")
print("rsl_rl   : ok  (LCP gradient-penalty patch present)")
print("kit      : ok  (PXR_WORK_THREAD_LIMIT caller-wins patches present)")
print("OK: icra2027 platform verified.")
