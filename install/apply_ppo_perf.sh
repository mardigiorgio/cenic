#!/usr/bin/env bash
# Apply just the performance patch to an existing CENIC venv, or to a staging directory.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
site="${1:-$root/.venv/lib/python3.12/site-packages}"
diff="$root/install/patches/rsl_rl_ppo_perf.patch"
if ! grep -q 'Lipschitz-constrained policy' "$site/rsl_rl/algorithms/ppo.py"; then
    echo "Expected the CENIC gradient penalty. Run install/install.sh first." >&2
    exit 1
fi
if patch -p1 -d "$site" -R --dry-run --force --silent --fuzz=0 < "$diff" >/dev/null 2>&1; then
    echo "CENIC PPO performance patch already applied."
    exit 0
fi
patch -p1 -d "$site" -N --dry-run --silent --fuzz=0 < "$diff"
patch -p1 -d "$site" -N --fuzz=0 < "$diff"
