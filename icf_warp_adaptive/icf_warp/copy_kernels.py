"""Small shared array utilities for the ICF pipeline.

The solver is f32 end to end, so the only copy anything still needs is a plain
same-dtype one — used where a stage must snapshot a caller-owned array (a
Newton state buffer, say) into scratch it controls rather than aliasing it.

The rest of this module exists for a performance reason rather than a
correctness one. A step clears a couple of dozen small accumulators, and at
these problem sizes a `wp.array.zero_()` costs a kernel launch (~2.5 us on the
reference GPU) almost regardless of how few bytes it touches — the clears were
measured at ~10% of the solver's GPU time, nearly all of it launch overhead.
`zero_many` collapses a group of same-dtype clears into one launch.
"""

# NB: deliberately no `from __future__ import annotations`. `_make_zero_kernel`
# annotates its kernel parameters with a closure-captured `dtype`; PEP 563 would
# turn those annotations into strings, and strings do not count as references
# when Python decides which closure cells to create, so `dtype` would be missing
# at kernel-build time (a bare NameError). Same constraint as icf/linalg.py.
from functools import cache

import warp as wp

wp.config.enable_backward = False


@wp.kernel
def _copy_f32(src: wp.array(dtype=wp.float32), dst: wp.array(dtype=wp.float32)):
    i = wp.tid()
    dst[i] = src[i]


@wp.kernel
def _fill_f32(value: wp.float32, dst: wp.array(dtype=wp.float32)):
    # `value` is a launch parameter, so a graph capture bakes it into the
    # recorded launch exactly as a scalar kernel argument would be.
    i = wp.tid()
    dst[i] = value


@cache
def _make_zero_kernel(dtype, count: int):
    """A kernel that zeros `count` arrays of `dtype` in one launch.

    Cached on (dtype, count) so each combination compiles once. Each array is
    bounds-checked independently, so they may differ in length.
    """
    zero = dtype(0)

    if count == 2:
        @wp.kernel(module="unique")
        def k2(a: wp.array(dtype=dtype), b: wp.array(dtype=dtype)):
            i = wp.tid()
            if i < a.shape[0]:
                a[i] = zero
            if i < b.shape[0]:
                b[i] = zero
        return k2

    if count == 3:
        @wp.kernel(module="unique")
        def k3(a: wp.array(dtype=dtype), b: wp.array(dtype=dtype), c: wp.array(dtype=dtype)):
            i = wp.tid()
            if i < a.shape[0]:
                a[i] = zero
            if i < b.shape[0]:
                b[i] = zero
            if i < c.shape[0]:
                c[i] = zero
        return k3

    @wp.kernel(module="unique")
    def k4(
        a: wp.array(dtype=dtype),
        b: wp.array(dtype=dtype),
        c: wp.array(dtype=dtype),
        d: wp.array(dtype=dtype),
    ):
        i = wp.tid()
        if i < a.shape[0]:
            a[i] = zero
        if i < b.shape[0]:
            b[i] = zero
        if i < c.shape[0]:
            c[i] = zero
        if i < d.shape[0]:
            d[i] = zero
    return k4


@cache
def _make_copy_kernel(dtype, count: int):
    """A kernel that runs `count` same-dtype copies in one launch.

    Cached on (dtype, count). Each destination is bounds-checked independently,
    so the pairs may differ in length.
    """
    if count == 2:
        @wp.kernel(module="unique")
        def c2(
            a_src: wp.array(dtype=dtype),
            a_dst: wp.array(dtype=dtype),
            b_src: wp.array(dtype=dtype),
            b_dst: wp.array(dtype=dtype),
        ):
            i = wp.tid()
            if i < a_dst.shape[0]:
                a_dst[i] = a_src[i]
            if i < b_dst.shape[0]:
                b_dst[i] = b_src[i]
        return c2

    @wp.kernel(module="unique")
    def c3(
        a_src: wp.array(dtype=dtype),
        a_dst: wp.array(dtype=dtype),
        b_src: wp.array(dtype=dtype),
        b_dst: wp.array(dtype=dtype),
        c_src: wp.array(dtype=dtype),
        c_dst: wp.array(dtype=dtype),
    ):
        i = wp.tid()
        if i < a_dst.shape[0]:
            a_dst[i] = a_src[i]
        if i < b_dst.shape[0]:
            b_dst[i] = b_src[i]
        if i < c_dst.shape[0]:
            c_dst[i] = c_src[i]
    return c3


def copy_many(*pairs: tuple[wp.array, wp.array]) -> None:
    """Run 2-3 same-dtype `(src, dst)` copies in a single launch.

    The same launch-bound reasoning as `zero_many`: a copy of a few hundred
    kilobytes costs about what an empty kernel costs, so what a step pays for
    its boundary snapshots is the number of launches, not the bytes.

    The pairs need not be the same length — each destination is bounds-checked —
    but the launch is sized by the longest, so grouping wildly different sizes
    wastes threads. Falls back to per-pair copies outside the fused range.
    """
    if not 2 <= len(pairs) <= 3:
        for src, dst in pairs:
            wp.launch(_copy_f32, dim=dst.shape[0], inputs=[src, dst], device=dst.device)
        return
    dtype = pairs[0][1].dtype
    flat: list[wp.array] = []
    for src, dst in pairs:
        if src.dtype is not dtype or dst.dtype is not dtype:
            raise TypeError(f"copy_many needs one dtype, got {dtype}, {src.dtype} and {dst.dtype}")
        flat.append(src if src.ndim == 1 else src.reshape(src.size))
        flat.append(dst if dst.ndim == 1 else dst.reshape(dst.size))
    wp.launch(
        _make_copy_kernel(dtype, len(pairs)),
        dim=max(dst.shape[0] for _src, dst in pairs),
        inputs=flat,
        device=flat[1].device,
    )


def zero_many(*arrays: wp.array) -> None:
    """Zero 2-4 same-dtype arrays in a single launch.

    The arrays need not be the same length — each is bounds-checked — but the
    launch is sized by the longest, so grouping arrays of wildly different sizes
    wastes threads. Group the small per-environment accumulators; leave a large
    buffer to its own `zero_()`.

    Falls back to per-array `zero_()` outside the fused range, so a caller never
    has to special-case the count.
    """
    if not 2 <= len(arrays) <= 4:
        for arr in arrays:
            arr.zero_()
        return
    dtype = arrays[0].dtype
    flat = []
    for arr in arrays:
        if arr.dtype is not dtype:
            raise TypeError(
                f"zero_many needs one dtype, got {dtype} and {arr.dtype}"
            )
        flat.append(arr if arr.ndim == 1 else arr.reshape(arr.size))
    wp.launch(
        _make_zero_kernel(dtype, len(flat)),
        dim=max(a.shape[0] for a in flat),
        inputs=flat,
        device=flat[0].device,
    )


__all__ = ["_copy_f32", "_fill_f32", "copy_many", "zero_many"]
