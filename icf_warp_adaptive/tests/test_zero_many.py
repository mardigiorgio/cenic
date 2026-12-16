"""`zero_many` fuses a group of small clears into one kernel launch.

At these problem sizes `wp.array.zero_()` costs a launch (~2.5 us) almost
regardless of size, and a substep clears ~20 small accumulators. The semantics
must be exactly "all of these are now zero": a missed array leaves stale
accumulator state for the next iteration.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from icf_warp.copy_kernels import zero_many


@pytest.mark.parametrize("count", [2, 3, 4])
def test_zeros_every_array(device, count):
    arrays = [wp.full(7 + i, 3.5 + i, dtype=wp.float32, device=device) for i in range(count)]
    zero_many(*arrays)
    wp.synchronize_device(device)
    for i, arr in enumerate(arrays):
        np.testing.assert_array_equal(arr.numpy(), np.zeros(7 + i, dtype=np.float32),
                                      err_msg=f"array {i} of {count} not cleared")


def test_ragged_lengths_are_bounds_checked(device):
    """A short array must not be over-written past its end, nor left dirty."""
    short = wp.full(3, 1.0, dtype=wp.float32, device=device)
    long = wp.full(64, 2.0, dtype=wp.float32, device=device)
    guard = wp.full(16, 9.0, dtype=wp.float32, device=device)
    zero_many(short, long)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(short.numpy(), np.zeros(3, dtype=np.float32))
    np.testing.assert_array_equal(long.numpy(), np.zeros(64, dtype=np.float32))
    # An unrelated allocation must be untouched (catches an over-long launch
    # writing into whatever happens to sit after the short array).
    np.testing.assert_array_equal(guard.numpy(), np.full(16, 9.0, dtype=np.float32))


def test_int_arrays(device):
    a = wp.full(5, 7, dtype=wp.int32, device=device)
    b = wp.full(9, -3, dtype=wp.int32, device=device)
    zero_many(a, b)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(a.numpy(), np.zeros(5, dtype=np.int32))
    np.testing.assert_array_equal(b.numpy(), np.zeros(9, dtype=np.int32))


def test_multidimensional_arrays_are_flattened(device):
    a = wp.full((4, 6), 1.25, dtype=wp.float32, device=device)
    b = wp.full((3, 3, 2), -2.0, dtype=wp.float32, device=device)
    zero_many(a, b)
    wp.synchronize_device(device)
    assert not a.numpy().any()
    assert not b.numpy().any()
    assert a.shape == (4, 6) and b.shape == (3, 3, 2), "shape must be preserved"


def test_mixed_dtypes_rejected(device):
    a = wp.zeros(4, dtype=wp.float32, device=device)
    b = wp.zeros(4, dtype=wp.int32, device=device)
    with pytest.raises(TypeError, match="one dtype"):
        zero_many(a, b)


@pytest.mark.parametrize("count", [1, 5])
def test_counts_outside_the_fused_range_still_clear(device, count):
    """Falls back to per-array zero_() so callers never special-case."""
    arrays = [wp.full(8, 4.0, dtype=wp.float32, device=device) for _ in range(count)]
    zero_many(*arrays)
    wp.synchronize_device(device)
    for arr in arrays:
        assert not arr.numpy().any()


def test_is_graph_capturable(device):
    """The solver clears inside a captured step, so this must record cleanly."""
    if not device.is_cuda:
        pytest.skip("graph capture requires CUDA")
    a = wp.zeros(32, dtype=wp.float32, device=device)
    b = wp.zeros(32, dtype=wp.float32, device=device)
    with wp.ScopedCapture(device=device) as cap:
        zero_many(a, b)
    a.fill_(5.0)
    b.fill_(5.0)
    wp.capture_launch(cap.graph)
    wp.synchronize_device(device)
    assert not a.numpy().any() and not b.numpy().any()
