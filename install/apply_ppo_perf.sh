#!/usr/bin/env bash
# Apply the two incremental performance patches to an existing CENIC venv.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
site="${1:-$root/.venv/lib/python3.12/site-packages}"
batches="$root/install/patches/rsl_rl_ppo_perf.patch"
shared="$root/install/patches/rsl_rl_ppo_shared.patch"
if ! grep -q 'Lipschitz-constrained policy' "$site/rsl_rl/algorithms/ppo.py"; then
    echo "Expected the CENIC gradient penalty. Run install/install.sh first." >&2
    exit 1
fi
applied() {
    patch -p1 -d "$site" -R --dry-run --force --silent --fuzz=0 < "$1" >/dev/null 2>&1
}
apply_patch_file() {
    patch -p1 -d "$site" -N --dry-run --silent --fuzz=0 < "$1"
    patch -p1 -d "$site" -N --fuzz=0 < "$1"
}
# The second patch overlaps the first, so check it first on a repeat install.
if applied "$shared" && grep -q '_flush_cenic_episodes' "$site/rsl_rl/utils/logger.py"; then
    echo "CENIC PPO performance patches already applied."
    exit 0
fi
if ! applied "$batches"; then
    apply_patch_file "$batches"
fi
apply_patch_file "$shared"
