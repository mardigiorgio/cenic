import sys
from pathlib import Path

import pytest

# `icf_warp` itself is installed (see `[build-system]` in pyproject.toml), so
# only the test-local `fixtures` module needs help being importable from an
# arbitrary pytest cwd.
_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import newton
import warp as wp

# Author joint position targets in the coordinate layout, indexed like
# `joint_q`. Newton reads this flag inside `ModelBuilder.add_joint`, not at
# `finalize()`, so it has to be set before any fixture builds a model -- hence
# at conftest import, ahead of `fixtures`.
newton.use_coord_layout_targets = True


@pytest.fixture(scope="session")
def device():
    """The Warp device the GPU tests run on.

    Session-scoped: `wp.init()` is idempotent, but the call pair was repeated
    inline in 17 places, which read like per-test setup rather than the
    one-time process initialization it is.
    """
    wp.init()
    return wp.get_device()
