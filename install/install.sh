#!/usr/bin/env bash
# icra2027 installer -- one command to a verified platform venv.
#
# Idempotent: re-running reuses existing clones and the existing venv.
# Layout contract: this repo, IsaacLab, newton-adaptive, icf_warp_adaptive and
# sap_warp (optional) are SIBLING directories. Paths are computed from this
# script's own location, so the parent directory may be named or moved freely.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODE_DIR="$(dirname "$ROOT")"

# --- preflight --------------------------------------------------------------
command -v uv >/dev/null || { echo "ERROR: uv not found -- install it first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
command -v git >/dev/null || { echo "ERROR: git not found" >&2; exit 1; }
# The task assets (USD) live in Git LFS; without git-lfs a clone silently
# holds pointer files and every scene fails to load.
git lfs version >/dev/null 2>&1 || { echo "ERROR: git-lfs not found -- install it (apt install git-lfs) and run 'git lfs install' first" >&2; exit 1; }
if command -v nvidia-smi >/dev/null 2>&1; then
    driver_major="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1)"
    if [ "${driver_major:-0}" -lt 580 ]; then
        echo "WARNING: NVIDIA driver ${driver_major:-unknown} < 580 -- Isaac Sim 6 requires >= 580." >&2
    fi
else
    echo "WARNING: nvidia-smi not found -- an NVIDIA GPU with driver >= 580 is required at runtime." >&2
fi
free_gb="$(df -B1G --output=avail "$CODE_DIR" 2>/dev/null | tail -1 | tr -d ' ' || echo 0)"
if [ "${free_gb:-0}" -lt 60 ]; then
    echo "WARNING: ~60 GB free disk recommended for the full platform; ${free_gb:-unknown} GB available." >&2
fi

# --- sibling clones ---------------------------------------------------------
# The IsaacLab fork's develop branch carries the whole Newton/SAP delta as
# real commits -- there is no patch step. Branches are the ones the paper's
# runs use; an existing clone is left on whatever it has checked out.
[ -d "$CODE_DIR/newton-adaptive" ] || git clone -b parity/icf-march https://github.com/mardigiorgio/newton-adaptive.git "$CODE_DIR/newton-adaptive"
# icf_warp_adaptive is the paper's contact solver (--solver icf / icf-adaptive);
# the IsaacLab Newton backend imports it from this sibling checkout.
[ -d "$CODE_DIR/icf_warp_adaptive" ] || git clone -b perf/contact-solve https://github.com/mardigiorgio/icf_warp_adaptive.git "$CODE_DIR/icf_warp_adaptive"
# sap_warp is optional: a failed/absent clone degrades the SAP solver variants
# to unavailable (verify.py warns) instead of aborting the install.
if [ ! -d "$CODE_DIR/sap_warp" ]; then
    git clone https://github.com/mardigiorgio/sap_warp.git "$CODE_DIR/sap_warp" \
        || echo "WARNING: sap_warp clone failed -- continuing with a MuJoCo-only install." >&2
fi
[ -d "$CODE_DIR/IsaacLab" ] || git clone -b develop https://github.com/mardigiorgio/IsaacLab.git "$CODE_DIR/IsaacLab"

# --- venv + locked platform (Isaac Sim + torch cu128 + editable Newton fork) -
cd "$ROOT"
# Venv scripts embed absolute paths; after a repo rename/move the old venv is
# silently broken (bad-interpreter shebangs, dead VIRTUAL_ENV), so recreate it
# whenever its recorded location no longer matches this checkout.
if [ -d .venv ] && ! grep -q "VIRTUAL_ENV='$ROOT/.venv'" .venv/bin/activate 2>/dev/null; then
    echo "Existing .venv was created at a different path; recreating it." >&2
    rm -rf .venv
fi
[ -d .venv ] || uv venv --python 3.12 .venv
# Default the Isaac Sim EULA acceptance for every interpreter start in this
# venv: the interactive prompt crashes captured-stdin contexts (pytest) and
# stalls detached (nohup) runs on a fresh install.
cat > .venv/lib/python3.12/site-packages/sitecustomize.py <<'PYEOF'
"""icra2027 venv bootstrap (written by install/install.sh).

Isaac Sim's one-time EULA check reads stdin when unset, which crashes
captured-stdin contexts (pytest) and stalls detached runs; default the
acceptance for every interpreter start in this venv.
"""
import os

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
PYEOF
uv sync --locked

# --- Isaac Lab editable extensions into the same venv -----------------------
# This step also installs Isaac Lab's own git-pinned Newton over the fork ...
VIRTUAL_ENV="$ROOT/.venv" OMNI_KIT_ACCEPT_EULA=YES "$CODE_DIR/IsaacLab/isaaclab.sh" -i

# --- ... so re-assert the editable Newton fork (and its mujoco 3.8 stack) ----
uv sync --inexact --locked
# rsl_rl carries a local change: the Lipschitz-constrained-policy gradient
# penalty in PPO.update (install/patches/rsl_rl_lcp.patch, Marco 2026-09-08).
# Idempotent: the marker comment says whether the venv's copy already has it.
SITE="$ROOT/.venv/lib/python3.12/site-packages"
if ! grep -q "Lipschitz-constrained policy" "$SITE/rsl_rl/algorithms/ppo.py"; then
    patch -p1 -N -d "$SITE" < "$ROOT/install/patches/rsl_rl_lcp.patch"
fi
# Kit hardcodes OpenUSD's work pool to 16 threads (omni.usd.config, and
# SimulationApp again), which makes the Newton USD physics import crash on
# about half the boots of a camera env. The two patches make a caller's own
# PXR_WORK_THREAD_LIMIT win; the launchers pin it to 1 (6/6 boots, 2026-09-08).
USD_CONFIG_DIR="$(ls -d "$SITE"/isaacsim/extscache/omni.usd.config-*/ | head -1)"
if ! grep -q "icra2027 patch" "$USD_CONFIG_DIR/omni/usd_config/extension.py"; then
    patch -p1 -N -d "$USD_CONFIG_DIR" < "$ROOT/install/patches/kit_usd_config_thread_limit.patch"
fi
if ! grep -q "icra2027 patch" "$SITE/isaacsim/exts/isaacsim.simulation_app/isaacsim/simulation_app/simulation_app.py"; then
    patch -p1 -N -d "$SITE/isaacsim/exts/isaacsim.simulation_app" < "$ROOT/install/patches/kit_simulation_app_thread_limit.patch"
fi

# --- SAP solver path --------------------------------------------------------
# The Newton fork probes $SAP_WARP_PATH and falls back to the sibling
# sap_warp clone; export SAP_WARP_PATH only for non-sibling layouts.
[ -d "$CODE_DIR/sap_warp" ] || echo "NOTE: sap_warp clone missing -- the sap / sap-adaptive solver variants will be disabled." >&2

# --- verify -----------------------------------------------------------------
uv run python "$ROOT/install/verify.py"
echo "Install complete. Activate with:  source $ROOT/.venv/bin/activate"
