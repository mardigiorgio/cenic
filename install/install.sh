#!/usr/bin/env bash
# Build the one environment every component runs in: .venv at the repository
# root. Safe to re-run: it reuses the venv and skips patches already applied.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# --- preflight --------------------------------------------------------------
command -v uv >/dev/null || { echo "ERROR: uv not found -- https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
# The task assets (USD) are Git LFS objects; a clone made without git-lfs
# holds pointer files and every scene fails to load.
git lfs version >/dev/null 2>&1 || { echo "ERROR: git-lfs not found -- install it, run 'git lfs install', then 'git lfs pull' in this repository" >&2; exit 1; }
if command -v nvidia-smi >/dev/null 2>&1; then
    driver_major="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1)"
    if [ "${driver_major:-0}" -lt 580 ]; then
        echo "WARNING: NVIDIA driver ${driver_major:-unknown} < 580 -- Isaac Sim 6 requires >= 580." >&2
    fi
else
    echo "WARNING: nvidia-smi not found -- an NVIDIA GPU with driver >= 580 is required at runtime." >&2
fi
free_gb="$(df -B1G --output=avail "$ROOT" 2>/dev/null | tail -1 | tr -d ' ' || echo 0)"
if [ "${free_gb:-0}" -lt 60 ]; then
    echo "WARNING: about 60 GB of free disk is needed; ${free_gb:-unknown} GB available." >&2
fi

# --- venv + locked layer (Isaac Sim, cu128 torch, the editable Newton fork) --
cd "$ROOT"
# Venv scripts embed absolute paths, so a venv made at another location is
# broken after the repository moves: recreate it.
if [ -d .venv ] && ! grep -q "VIRTUAL_ENV='$ROOT/.venv'" .venv/bin/activate 2>/dev/null; then
    echo "Existing .venv was created at a different path; recreating it." >&2
    rm -rf .venv
fi
[ -d .venv ] || uv venv --python 3.12 .venv
SITE="$ROOT/.venv/lib/python3.12/site-packages"
# Isaac Sim's one-time EULA check reads stdin when the variable is unset, which
# crashes captured-stdin contexts (pytest) and stalls detached runs.
cat > "$SITE/sitecustomize.py" <<'PYEOF'
"""Written by install/install.sh: accept the Isaac Sim EULA for every interpreter start in this venv."""
import os

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
PYEOF
uv sync --locked

# --- Isaac Lab, editable from IsaacLab/source --------------------------------
# Isaac Lab's installer resolves its dependencies at install time, outside
# uv.lock; install/constraints.txt holds those versions fixed.
# This step also installs Isaac Lab's own pinned upstream Newton over the fork ...
VIRTUAL_ENV="$ROOT/.venv" OMNI_KIT_ACCEPT_EULA=YES UV_CONSTRAINT="$ROOT/install/constraints.txt" "$ROOT/IsaacLab/isaaclab.sh" -i

# --- ... so put the editable Newton fork and its mujoco stack back ------------
uv sync --inexact --locked

# --- patches to installed packages (install/patches) --------------------------
# Each is applied once; its marker comment in the patched file says so.
# --binary: one target has CRLF line endings, which the patch file carries.
# rsl_rl: a Lipschitz gradient penalty added to the PPO loss, so the update
# differs from stock rsl_rl.
if ! grep -q "Lipschitz-constrained policy" "$SITE/rsl_rl/algorithms/ppo.py"; then
    patch --binary -p1 -N -d "$SITE" < "$ROOT/install/patches/rsl_rl_lcp.patch"
fi
bash "$ROOT/install/apply_ppo_perf.sh" "$SITE"
# Kit sets OpenUSD's work-pool size itself, in two places, overriding the
# caller's PXR_WORK_THREAD_LIMIT. The launchers export a limit of one thread to
# keep the Newton USD physics import off a multi-threaded pool; the patches let
# a caller's value win.
USD_CONFIG_DIR="$(ls -d "$SITE"/isaacsim/extscache/omni.usd.config-*/ | head -1)"
if ! grep -q "install/patches" "$USD_CONFIG_DIR/omni/usd_config/extension.py"; then
    patch --binary -p1 -N -d "$USD_CONFIG_DIR" < "$ROOT/install/patches/kit_usd_config_thread_limit.patch"
fi
if ! grep -q "install/patches" "$SITE/isaacsim/exts/isaacsim.simulation_app/isaacsim/simulation_app/simulation_app.py"; then
    patch --binary -p1 -N -d "$SITE/isaacsim/exts/isaacsim.simulation_app" < "$ROOT/install/patches/kit_simulation_app_thread_limit.patch"
fi

# --- verify -----------------------------------------------------------------
"$ROOT/.venv/bin/python" "$ROOT/install/verify.py"
echo "Install complete. Activate with:  source $ROOT/.venv/bin/activate"
