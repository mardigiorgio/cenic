"""Blocked Cholesky kernels, the linear solve behind the ICF Newton direction.

Based on NVIDIA Warp's tile blocked-Cholesky example, adapted here for the
batched and masked solve paths ICF needs: one system per environment, with
converged environments masked out of the factorization.
https://github.com/NVIDIA/warp/blob/main/warp/examples/tile/example_tile_block_cholesky.py
"""

from functools import cache

import warp as wp

# Threads per block for a *single-tile* dense Cholesky, by system size. A dense
# n x n factorization is n sequential column steps, each ending in a block-wide
# barrier, and the parallel work inside a step shrinks as it descends; past the
# first warp the extra lanes largely arrive at the barrier early and wait.
# Narrow blocks instead let an SM host more environments at once, which is what
# hides that latency. Measured in isolation (RTX 4070, 4096 environments, 200
# launches, us/launch):
#
#   n     32 thr    64 thr   128 thr   256 thr
#    6      18.6      24.0      46.1      91.6
#   12      40.9      60.7     104.2     211.2
#   18      63.5      80.6     134.8     251.1
#   25      93.8     148.5     185.9     279.2
#   32     132.9     206.8     360.6     570.8
#   40     504.1     437.6     757.1     771.1
#   49    1866.6    1076.5     821.2    1505.1
#   64    3899.1    2617.5    2235.8    2599.7
#
# One warp wins outright up to 32, where a tile row still fits in it; above that
# the factorization needs the lanes more than the occupancy and the optimum
# walks up. This is the single-tile rule only -- the blocked walk's tiles are
# `block_size`-square regardless of n, so it keeps its own 128.
_SINGLE_TILE_THREADS = ((32, 32), (40, 64))
_SINGLE_TILE_THREADS_WIDE = 128


def single_tile_cholesky_block_dim(n: int) -> int:
    """Block width for an `n`-square Cholesky factored as one whole tile."""
    for limit, threads in _SINGLE_TILE_THREADS:
        if n <= limit:
            return threads
    return _SINGLE_TILE_THREADS_WIDE


@cache
def create_blocked_cholesky_kernel_batched_masked(block_size: int, dtype=wp.float32):
    @wp.kernel(module="unique")
    def blocked_cholesky_kernel_batched_masked(
        A: wp.array(dtype=dtype, ndim=3),
        L: wp.array(dtype=dtype, ndim=3),
        active_matrix_size_arr: wp.array(dtype=int, ndim=1),
        env_active: wp.array(dtype=int),
    ):
        env, tid_block = wp.tid()
        if env_active[env] == 0:
            return

        num_threads_per_block = wp.block_dim()
        active_matrix_size = active_matrix_size_arr[0]

        A_env = A[env]
        L_env = L[env]

        n = ((active_matrix_size + block_size - 1) // block_size) * block_size

        for k in range(0, n, block_size):
            end = k + block_size

            A_kk_tile = wp.tile_load(
                A_env,
                shape=(block_size, block_size),
                offset=(k, k),
                storage="shared",
            )

            if k + block_size > active_matrix_size:
                num_tile_elements = block_size * block_size
                num_iterations = (num_tile_elements + num_threads_per_block - 1) // num_threads_per_block
                for it in range(num_iterations):
                    linear_index = tid_block + it * num_threads_per_block
                    linear_index = linear_index % num_tile_elements
                    row = linear_index // block_size
                    col = linear_index % block_size
                    value = A_kk_tile[row, col]
                    if k + row >= active_matrix_size or k + col >= active_matrix_size:
                        value = wp.where(row == col, dtype(1.0), dtype(0.0))
                    A_kk_tile[row, col] = value

            if k > 0:
                for j in range(0, k, block_size):
                    L_block = wp.tile_load(L_env, shape=(block_size, block_size), offset=(k, j))
                    L_block_T = wp.tile_transpose(L_block)
                    wp.tile_matmul(L_block, L_block_T, A_kk_tile, alpha=-1.0)

            L_kk_tile = wp.tile_cholesky(A_kk_tile)
            wp.tile_store(L_env, L_kk_tile, offset=(k, k))

            for i in range(end, n, block_size):
                A_ik_tile = wp.tile_load(
                    A_env,
                    shape=(block_size, block_size),
                    offset=(i, k),
                    storage="shared",
                )

                if i + block_size > active_matrix_size or k + block_size > active_matrix_size:
                    num_tile_elements = block_size * block_size
                    num_iterations = (num_tile_elements + num_threads_per_block - 1) // num_threads_per_block
                    for it in range(num_iterations):
                        linear_index = tid_block + it * num_threads_per_block
                        linear_index = linear_index % num_tile_elements
                        row = linear_index // block_size
                        col = linear_index % block_size
                        value = A_ik_tile[row, col]
                        if i + row >= active_matrix_size or k + col >= active_matrix_size:
                            value = wp.where(i + row == k + col, dtype(1.0), dtype(0.0))
                        A_ik_tile[row, col] = value

                if k > 0:
                    for j in range(0, k, block_size):
                        L_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(i, j))
                        L_2_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(k, j))
                        L_T_tile = wp.tile_transpose(L_2_tile)
                        wp.tile_matmul(L_tile, L_T_tile, A_ik_tile, alpha=-1.0)

                t = wp.tile_transpose(A_ik_tile)
                wp.tile_lower_solve_inplace(L_kk_tile, t)
                sol_tile = wp.tile_transpose(t)
                wp.tile_store(L_env, sol_tile, offset=(i, k))

    return blocked_cholesky_kernel_batched_masked


@cache
def create_single_tile_cholesky_factor_solve_masked(n: int, dtype=wp.float32):
    """Factor and solve an `n` x `n` system per environment as one whole tile.

    The blocked kernels exist to walk a matrix wider than one tile. When the
    whole matrix *is* one tile — which the default tile chooser makes the case
    for every model up to 32 DOF — that machinery is pure overhead, and two
    details of it are expensive: the triangular substitutions run as
    `(n, 1)`-shaped `tile_matmul`s, which is a degenerate GEMM, and they reload
    `L` from global memory that the factorization in the same kernel had just
    written.

    `wp.tile_cholesky_solve` does both substitutions in one op against a 1-D
    right-hand side and against the factor still in registers/shared, so this
    path keeps `L` entirely on chip.

    `A`'s padding rows/columns must already hold the identity — the ICF solve
    fills them once at allocation (`_init_padding_block`) — since there is no
    active-size masking here.
    """

    @wp.kernel(module="unique")
    def single_tile_cholesky_factor_solve_masked(
        A: wp.array(dtype=dtype, ndim=3),
        L: wp.array(dtype=dtype, ndim=3),
        b: wp.array(dtype=dtype, ndim=2),
        x: wp.array(dtype=dtype, ndim=2),
        env_active: wp.array(dtype=int),
    ):
        env, _tid_block = wp.tid()
        if env_active[env] == 0:
            return

        A_tile = wp.tile_load(A[env], shape=(n, n), storage="shared")
        L_tile = wp.tile_cholesky(A_tile)
        wp.tile_store(L[env], L_tile)

        rhs = wp.tile_load(b[env], shape=(n,))
        sol = wp.tile_cholesky_solve(L_tile, rhs)
        wp.tile_store(x[env], sol)

    return single_tile_cholesky_factor_solve_masked


@cache
def create_blocked_cholesky_factor_solve_kernel_batched_masked(block_size: int, dtype=wp.float32):
    """Factorize A = L Lᵀ and solve L Lᵀ x = b for one rhs, in a single kernel.

    Same arithmetic as `create_blocked_cholesky_kernel_batched_masked` followed
    by `create_blocked_cholesky_solve_kernel_batched_masked`, fused so the two
    halves share a launch and, more to the point, so the substitutions read the
    `L` tiles the factorization has just written while they are still in cache
    rather than after a round trip to DRAM through a kernel boundary.

    Worth the duplicated loop bodies because the Newton direction is solved once
    per Newton iteration on a matrix small enough that the launch and the reload
    were a real share of its cost. With the default tile chooser most models
    factor in a single block, where the fused form reloads a tile the block
    itself stored a few instructions earlier.
    """

    @wp.kernel(module="unique")
    def blocked_cholesky_factor_solve_batched_masked(
        A: wp.array(dtype=dtype, ndim=3),
        L: wp.array(dtype=dtype, ndim=3),
        b: wp.array(dtype=dtype, ndim=3),
        x: wp.array(dtype=dtype, ndim=3),
        y: wp.array(dtype=dtype, ndim=3),
        active_matrix_size_arr: wp.array(dtype=int, ndim=1),
        env_active: wp.array(dtype=int),
    ):
        env, tid_block = wp.tid()
        if env_active[env] == 0:
            return

        num_threads_per_block = wp.block_dim()
        active_matrix_size = active_matrix_size_arr[0]

        A_env = A[env]
        L_env = L[env]
        b_env = b[env]
        x_env = x[env]
        y_env = y[env]

        n = ((active_matrix_size + block_size - 1) // block_size) * block_size

        # -- Factorization -----------------------------------------------------
        for k in range(0, n, block_size):
            end = k + block_size

            A_kk_tile = wp.tile_load(
                A_env,
                shape=(block_size, block_size),
                offset=(k, k),
                storage="shared",
            )

            if k + block_size > active_matrix_size:
                num_tile_elements = block_size * block_size
                num_iterations = (num_tile_elements + num_threads_per_block - 1) // num_threads_per_block
                for it in range(num_iterations):
                    linear_index = tid_block + it * num_threads_per_block
                    linear_index = linear_index % num_tile_elements
                    row = linear_index // block_size
                    col = linear_index % block_size
                    value = A_kk_tile[row, col]
                    if k + row >= active_matrix_size or k + col >= active_matrix_size:
                        value = wp.where(row == col, dtype(1.0), dtype(0.0))
                    A_kk_tile[row, col] = value

            if k > 0:
                for j in range(0, k, block_size):
                    L_block = wp.tile_load(L_env, shape=(block_size, block_size), offset=(k, j))
                    L_block_T = wp.tile_transpose(L_block)
                    wp.tile_matmul(L_block, L_block_T, A_kk_tile, alpha=-1.0)

            L_kk_tile = wp.tile_cholesky(A_kk_tile)
            wp.tile_store(L_env, L_kk_tile, offset=(k, k))

            for i in range(end, n, block_size):
                A_ik_tile = wp.tile_load(
                    A_env,
                    shape=(block_size, block_size),
                    offset=(i, k),
                    storage="shared",
                )

                if i + block_size > active_matrix_size or k + block_size > active_matrix_size:
                    num_tile_elements = block_size * block_size
                    num_iterations = (num_tile_elements + num_threads_per_block - 1) // num_threads_per_block
                    for it in range(num_iterations):
                        linear_index = tid_block + it * num_threads_per_block
                        linear_index = linear_index % num_tile_elements
                        row = linear_index // block_size
                        col = linear_index % block_size
                        value = A_ik_tile[row, col]
                        if i + row >= active_matrix_size or k + col >= active_matrix_size:
                            value = wp.where(i + row == k + col, dtype(1.0), dtype(0.0))
                        A_ik_tile[row, col] = value

                if k > 0:
                    for j in range(0, k, block_size):
                        L_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(i, j))
                        L_2_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(k, j))
                        L_T_tile = wp.tile_transpose(L_2_tile)
                        wp.tile_matmul(L_tile, L_T_tile, A_ik_tile, alpha=-1.0)

                t = wp.tile_transpose(A_ik_tile)
                wp.tile_lower_solve_inplace(L_kk_tile, t)
                sol_tile = wp.tile_transpose(t)
                wp.tile_store(L_env, sol_tile, offset=(i, k))

        # -- Forward substitution: L y = b -------------------------------------
        for i in range(0, n, block_size):
            rhs_tile = wp.tile_load(b_env, shape=(block_size, 1), offset=(i, 0))

            if i > 0:
                for j in range(0, i, block_size):
                    L_block = wp.tile_load(L_env, shape=(block_size, block_size), offset=(i, j))
                    y_block = wp.tile_load(y_env, shape=(block_size, 1), offset=(j, 0))
                    wp.tile_matmul(L_block, y_block, rhs_tile, alpha=-1.0)

            L_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(i, i))
            wp.tile_lower_solve_inplace(L_tile, rhs_tile)
            wp.tile_store(y_env, rhs_tile, offset=(i, 0))

        # -- Back substitution: Lᵀ x = y ---------------------------------------
        for i in range(n - block_size, -1, -block_size):
            rhs_tile = wp.tile_load(y_env, shape=(block_size, 1), offset=(i, 0))

            if i + block_size < n:
                for j in range(i + block_size, n, block_size):
                    L_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(j, i))
                    L_T_tile = wp.tile_transpose(L_tile)
                    x_tile = wp.tile_load(x_env, shape=(block_size, 1), offset=(j, 0))
                    wp.tile_matmul(L_T_tile, x_tile, rhs_tile, alpha=-1.0)

            L_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(i, i))
            wp.tile_upper_solve_inplace(wp.tile_transpose(L_tile), rhs_tile)
            wp.tile_store(x_env, rhs_tile, offset=(i, 0))

    return blocked_cholesky_factor_solve_batched_masked

@cache
def create_blocked_cholesky_factor_solve_kernel_batched_masked_compact(block_size: int, dtype=wp.float32):
    """Factorize A = L Lᵀ and solve L Lᵀ x = b for one rhs, in a single kernel.

    Same arithmetic as `create_blocked_cholesky_kernel_batched_masked` followed
    by `create_blocked_cholesky_solve_kernel_batched_masked`, fused so the two
    halves share a launch and, more to the point, so the substitutions read the
    `L` tiles the factorization has just written while they are still in cache
    rather than after a round trip to DRAM through a kernel boundary.

    Worth the duplicated loop bodies because the Newton direction is solved once
    per Newton iteration on a matrix small enough that the launch and the reload
    were a real share of its cost. With the default tile chooser most models
    factor in a single block, where the fused form reloads a tile the block
    itself stored a few instructions earlier.
    """

    @wp.kernel(module="unique")
    def blocked_cholesky_factor_solve_batched_masked_compact(
        active_map: wp.array(dtype=int),
        active_count: wp.array(dtype=int),
        A: wp.array(dtype=dtype, ndim=3),
        L: wp.array(dtype=dtype, ndim=3),
        b: wp.array(dtype=dtype, ndim=3),
        x: wp.array(dtype=dtype, ndim=3),
        y: wp.array(dtype=dtype, ndim=3),
        active_matrix_size_arr: wp.array(dtype=int, ndim=1),
        env_active: wp.array(dtype=int),
    ):
        raw, tid_block = wp.tid()
        if raw >= active_count[0]:
            return
        env = active_map[raw]
        if env_active[env] == 0:
            return

        num_threads_per_block = wp.block_dim()
        active_matrix_size = active_matrix_size_arr[0]

        A_env = A[env]
        L_env = L[env]
        b_env = b[env]
        x_env = x[env]
        y_env = y[env]

        n = ((active_matrix_size + block_size - 1) // block_size) * block_size

        # -- Factorization -----------------------------------------------------
        for k in range(0, n, block_size):
            end = k + block_size

            A_kk_tile = wp.tile_load(
                A_env,
                shape=(block_size, block_size),
                offset=(k, k),
                storage="shared",
            )

            if k + block_size > active_matrix_size:
                num_tile_elements = block_size * block_size
                num_iterations = (num_tile_elements + num_threads_per_block - 1) // num_threads_per_block
                for it in range(num_iterations):
                    linear_index = tid_block + it * num_threads_per_block
                    linear_index = linear_index % num_tile_elements
                    row = linear_index // block_size
                    col = linear_index % block_size
                    value = A_kk_tile[row, col]
                    if k + row >= active_matrix_size or k + col >= active_matrix_size:
                        value = wp.where(row == col, dtype(1.0), dtype(0.0))
                    A_kk_tile[row, col] = value

            if k > 0:
                for j in range(0, k, block_size):
                    L_block = wp.tile_load(L_env, shape=(block_size, block_size), offset=(k, j))
                    L_block_T = wp.tile_transpose(L_block)
                    wp.tile_matmul(L_block, L_block_T, A_kk_tile, alpha=-1.0)

            L_kk_tile = wp.tile_cholesky(A_kk_tile)
            wp.tile_store(L_env, L_kk_tile, offset=(k, k))

            for i in range(end, n, block_size):
                A_ik_tile = wp.tile_load(
                    A_env,
                    shape=(block_size, block_size),
                    offset=(i, k),
                    storage="shared",
                )

                if i + block_size > active_matrix_size or k + block_size > active_matrix_size:
                    num_tile_elements = block_size * block_size
                    num_iterations = (num_tile_elements + num_threads_per_block - 1) // num_threads_per_block
                    for it in range(num_iterations):
                        linear_index = tid_block + it * num_threads_per_block
                        linear_index = linear_index % num_tile_elements
                        row = linear_index // block_size
                        col = linear_index % block_size
                        value = A_ik_tile[row, col]
                        if i + row >= active_matrix_size or k + col >= active_matrix_size:
                            value = wp.where(i + row == k + col, dtype(1.0), dtype(0.0))
                        A_ik_tile[row, col] = value

                if k > 0:
                    for j in range(0, k, block_size):
                        L_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(i, j))
                        L_2_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(k, j))
                        L_T_tile = wp.tile_transpose(L_2_tile)
                        wp.tile_matmul(L_tile, L_T_tile, A_ik_tile, alpha=-1.0)

                t = wp.tile_transpose(A_ik_tile)
                wp.tile_lower_solve_inplace(L_kk_tile, t)
                sol_tile = wp.tile_transpose(t)
                wp.tile_store(L_env, sol_tile, offset=(i, k))

        # -- Forward substitution: L y = b -------------------------------------
        for i in range(0, n, block_size):
            rhs_tile = wp.tile_load(b_env, shape=(block_size, 1), offset=(i, 0))

            if i > 0:
                for j in range(0, i, block_size):
                    L_block = wp.tile_load(L_env, shape=(block_size, block_size), offset=(i, j))
                    y_block = wp.tile_load(y_env, shape=(block_size, 1), offset=(j, 0))
                    wp.tile_matmul(L_block, y_block, rhs_tile, alpha=-1.0)

            L_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(i, i))
            wp.tile_lower_solve_inplace(L_tile, rhs_tile)
            wp.tile_store(y_env, rhs_tile, offset=(i, 0))

        # -- Back substitution: Lᵀ x = y ---------------------------------------
        for i in range(n - block_size, -1, -block_size):
            rhs_tile = wp.tile_load(y_env, shape=(block_size, 1), offset=(i, 0))

            if i + block_size < n:
                for j in range(i + block_size, n, block_size):
                    L_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(j, i))
                    L_T_tile = wp.tile_transpose(L_tile)
                    x_tile = wp.tile_load(x_env, shape=(block_size, 1), offset=(j, 0))
                    wp.tile_matmul(L_T_tile, x_tile, rhs_tile, alpha=-1.0)

            L_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(i, i))
            wp.tile_upper_solve_inplace(wp.tile_transpose(L_tile), rhs_tile)
            wp.tile_store(x_env, rhs_tile, offset=(i, 0))

    return blocked_cholesky_factor_solve_batched_masked_compact



@cache
def create_blocked_cholesky_solve_kernel_batched_masked(block_size: int, dtype=wp.float32):
    @wp.kernel(module="unique")
    def blocked_cholesky_solve_kernel_batched_masked(
        L: wp.array(dtype=dtype, ndim=3),
        b: wp.array(dtype=dtype, ndim=3),
        x: wp.array(dtype=dtype, ndim=3),
        y: wp.array(dtype=dtype, ndim=3),
        active_matrix_size_arr: wp.array(dtype=int, ndim=1),
        env_active: wp.array(dtype=int),
    ):
        env, _tid_block = wp.tid()
        if env_active[env] == 0:
            return

        active_matrix_size = active_matrix_size_arr[0]

        L_env = L[env]
        b_env = b[env]
        x_env = x[env]
        y_env = y[env]

        n = ((active_matrix_size + block_size - 1) // block_size) * block_size

        for i in range(0, n, block_size):
            rhs_tile = wp.tile_load(b_env, shape=(block_size, 1), offset=(i, 0))

            if i > 0:
                for j in range(0, i, block_size):
                    L_block = wp.tile_load(L_env, shape=(block_size, block_size), offset=(i, j))
                    y_block = wp.tile_load(y_env, shape=(block_size, 1), offset=(j, 0))
                    wp.tile_matmul(L_block, y_block, rhs_tile, alpha=-1.0)

            L_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(i, i))
            wp.tile_lower_solve_inplace(L_tile, rhs_tile)
            wp.tile_store(y_env, rhs_tile, offset=(i, 0))

        for i in range(n - block_size, -1, -block_size):
            rhs_tile = wp.tile_load(y_env, shape=(block_size, 1), offset=(i, 0))

            if i + block_size < n:
                for j in range(i + block_size, n, block_size):
                    L_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(j, i))
                    L_T_tile = wp.tile_transpose(L_tile)
                    x_tile = wp.tile_load(x_env, shape=(block_size, 1), offset=(j, 0))
                    wp.tile_matmul(L_T_tile, x_tile, rhs_tile, alpha=-1.0)

            L_tile = wp.tile_load(L_env, shape=(block_size, block_size), offset=(i, i))
            wp.tile_upper_solve_inplace(wp.tile_transpose(L_tile), rhs_tile)
            wp.tile_store(x_env, rhs_tile, offset=(i, 0))

    return blocked_cholesky_solve_kernel_batched_masked


@cache
def create_sparse_block_cholesky(nb: int, bs: int, bodies_per_block: int, block_dim: int, dtype=wp.float32):
    mask_elems = nb * nb
    mask_trips = (mask_elems + block_dim - 1) // block_dim

    @wp.kernel(module="unique")
    def sparse_block_cholesky_factor_solve(
        A: wp.array(dtype=dtype, ndim=3),
        L: wp.array(dtype=dtype, ndim=3),
        b: wp.array(dtype=dtype, ndim=3),
        x: wp.array(dtype=dtype, ndim=3),
        y: wp.array(dtype=dtype, ndim=3),
        env_active: wp.array(dtype=int),
        pair_patch: wp.array(dtype=int, ndim=3),
        nb_rt: int,
        usable: wp.array(dtype=int),
    ):
        env, tid = wp.tid()
        if env_active[env] == 0:
            return
        A_env = A[env]
        L_env = L[env]
        b_env = b[env]
        x_env = x[env]
        y_env = y[env]
        # Block-nonzero mask, shared: seeded from the body-pair adjacency.
        mask = wp.tile_zeros(shape=(nb, nb), dtype=dtype, storage="shared")
        for it in range(mask_trips):
            idx = tid + it * block_dim
            idx = wp.min(idx, mask_elems - 1)
            I = idx / nb
            J = idx - I * nb
            v = dtype(0.0)
            if I == J:
                v = dtype(1.0)
            else:
                for u in range(bodies_per_block):
                    for w in range(bodies_per_block):
                        if pair_patch[env, I * bodies_per_block + u, J * bodies_per_block + w] >= 0:
                            v = dtype(1.0)
            mask[I, J] = v
        # Blocks outside the mask are never assembled during the march (the
        # base pass is skipped there), so they hold stale values: zero the
        # unmarked strictly-lower blocks the walk could touch as fill-in.
        Z = wp.tile_zeros(shape=(bs, bs), dtype=dtype)
        for i in range(nb_rt):
            for j in range(i):
                if mask[i, j] == dtype(0.0):
                    wp.tile_store(A_env, Z, offset=(i * bs, j * bs))
        # -- Right-looking block factorization -------------------------------
        for k in range(nb_rt):
            Akk = wp.tile_load(A_env, shape=(bs, bs), offset=(k * bs, k * bs), storage="shared")
            Lkk = wp.tile_cholesky(Akk)
            wp.tile_store(L_env, Lkk, offset=(k * bs, k * bs))
            for i in range(k + 1, nb_rt):
                if mask[i, k] != dtype(0.0):
                    Aik = wp.tile_load(A_env, shape=(bs, bs), offset=(i * bs, k * bs), storage="shared")
                    t = wp.tile_transpose(Aik)
                    wp.tile_lower_solve_inplace(Lkk, t)
                    Lik = wp.tile_transpose(t)
                    wp.tile_store(L_env, Lik, offset=(i * bs, k * bs))
                    for j in range(k + 1, i + 1):
                        if mask[j, k] != dtype(0.0):
                            Ljk = wp.tile_load(L_env, shape=(bs, bs), offset=(j * bs, k * bs))
                            Aij = wp.tile_load(A_env, shape=(bs, bs), offset=(i * bs, j * bs), storage="shared")
                            wp.tile_matmul(Lik, wp.tile_transpose(Ljk), Aij, alpha=-1.0)
                            wp.tile_store(A_env, Aij, offset=(i * bs, j * bs))
                            mask[i, j] = dtype(1.0)
        # -- Forward substitution L y = b, block-sparse ------------------------
        for i in range(nb_rt):
            r = wp.tile_load(b_env, shape=(bs, 1), offset=(i * bs, 0))
            for k in range(i):
                if mask[i, k] != dtype(0.0):
                    Lik2 = wp.tile_load(L_env, shape=(bs, bs), offset=(i * bs, k * bs))
                    yk = wp.tile_load(y_env, shape=(bs, 1), offset=(k * bs, 0))
                    wp.tile_matmul(Lik2, yk, r, alpha=-1.0)
            Lii = wp.tile_load(L_env, shape=(bs, bs), offset=(i * bs, i * bs))
            wp.tile_lower_solve_inplace(Lii, r)
            wp.tile_store(y_env, r, offset=(i * bs, 0))
        # -- Back substitution L^T x = y, block-sparse -------------------------
        for i in range(nb_rt - 1, -1, -1):
            r = wp.tile_load(y_env, shape=(bs, 1), offset=(i * bs, 0))
            for k in range(i + 1, nb_rt):
                if mask[k, i] != dtype(0.0):
                    Lki = wp.tile_load(L_env, shape=(bs, bs), offset=(k * bs, i * bs))
                    xk = wp.tile_load(x_env, shape=(bs, 1), offset=(k * bs, 0))
                    wp.tile_matmul(wp.tile_transpose(Lki), xk, r, alpha=-1.0)
            Lii2 = wp.tile_load(L_env, shape=(bs, bs), offset=(i * bs, i * bs))
            wp.tile_upper_solve_inplace(wp.tile_transpose(Lii2), r)
            wp.tile_store(x_env, r, offset=(i * bs, 0))
        # Usability verdict (was a separate launch): the solution is usable
        # only if finite throughout; one lane scans it, the rest idle.
        if tid == 0:
            ok = int(1)
            for q in range(nb_rt * bs):
                v = x_env[q, 0]
                if wp.isnan(v) or wp.abs(v) > dtype(1.0e30):
                    ok = int(0)
            usable[env] = ok

    return sparse_block_cholesky_factor_solve


@cache
def create_sparse_block_cholesky_compact(nb: int, bs: int, bodies_per_block: int, block_dim: int, dtype=wp.float32):
    mask_elems = nb * nb
    mask_trips = (mask_elems + block_dim - 1) // block_dim

    @wp.kernel(module="unique")
    def sparse_block_cholesky_factor_solve_compact(
        active_map: wp.array(dtype=int),
        active_count: wp.array(dtype=int),
        A: wp.array(dtype=dtype, ndim=3),
        L: wp.array(dtype=dtype, ndim=3),
        b: wp.array(dtype=dtype, ndim=3),
        x: wp.array(dtype=dtype, ndim=3),
        y: wp.array(dtype=dtype, ndim=3),
        env_active: wp.array(dtype=int),
        pair_patch: wp.array(dtype=int, ndim=3),
        nb_rt: int,
        usable: wp.array(dtype=int),
    ):
        raw, tid = wp.tid()
        if raw >= active_count[0]:
            return
        env = active_map[raw]
        if env_active[env] == 0:
            return
        A_env = A[env]
        L_env = L[env]
        b_env = b[env]
        x_env = x[env]
        y_env = y[env]
        # Block-nonzero mask, shared: seeded from the body-pair adjacency.
        mask = wp.tile_zeros(shape=(nb, nb), dtype=dtype, storage="shared")
        for it in range(mask_trips):
            idx = tid + it * block_dim
            idx = wp.min(idx, mask_elems - 1)
            I = idx / nb
            J = idx - I * nb
            v = dtype(0.0)
            if I == J:
                v = dtype(1.0)
            else:
                for u in range(bodies_per_block):
                    for w in range(bodies_per_block):
                        if pair_patch[env, I * bodies_per_block + u, J * bodies_per_block + w] >= 0:
                            v = dtype(1.0)
            mask[I, J] = v
        # Blocks outside the mask are never assembled during the march (the
        # base pass is skipped there), so they hold stale values: zero the
        # unmarked strictly-lower blocks the walk could touch as fill-in.
        Z = wp.tile_zeros(shape=(bs, bs), dtype=dtype)
        for i in range(nb_rt):
            for j in range(i):
                if mask[i, j] == dtype(0.0):
                    wp.tile_store(A_env, Z, offset=(i * bs, j * bs))
        # -- Right-looking block factorization -------------------------------
        for k in range(nb_rt):
            Akk = wp.tile_load(A_env, shape=(bs, bs), offset=(k * bs, k * bs), storage="shared")
            Lkk = wp.tile_cholesky(Akk)
            wp.tile_store(L_env, Lkk, offset=(k * bs, k * bs))
            for i in range(k + 1, nb_rt):
                if mask[i, k] != dtype(0.0):
                    Aik = wp.tile_load(A_env, shape=(bs, bs), offset=(i * bs, k * bs), storage="shared")
                    t = wp.tile_transpose(Aik)
                    wp.tile_lower_solve_inplace(Lkk, t)
                    Lik = wp.tile_transpose(t)
                    wp.tile_store(L_env, Lik, offset=(i * bs, k * bs))
                    for j in range(k + 1, i + 1):
                        if mask[j, k] != dtype(0.0):
                            Ljk = wp.tile_load(L_env, shape=(bs, bs), offset=(j * bs, k * bs))
                            Aij = wp.tile_load(A_env, shape=(bs, bs), offset=(i * bs, j * bs), storage="shared")
                            wp.tile_matmul(Lik, wp.tile_transpose(Ljk), Aij, alpha=-1.0)
                            wp.tile_store(A_env, Aij, offset=(i * bs, j * bs))
                            mask[i, j] = dtype(1.0)
        # -- Forward substitution L y = b, block-sparse ------------------------
        for i in range(nb_rt):
            r = wp.tile_load(b_env, shape=(bs, 1), offset=(i * bs, 0))
            for k in range(i):
                if mask[i, k] != dtype(0.0):
                    Lik2 = wp.tile_load(L_env, shape=(bs, bs), offset=(i * bs, k * bs))
                    yk = wp.tile_load(y_env, shape=(bs, 1), offset=(k * bs, 0))
                    wp.tile_matmul(Lik2, yk, r, alpha=-1.0)
            Lii = wp.tile_load(L_env, shape=(bs, bs), offset=(i * bs, i * bs))
            wp.tile_lower_solve_inplace(Lii, r)
            wp.tile_store(y_env, r, offset=(i * bs, 0))
        # -- Back substitution L^T x = y, block-sparse -------------------------
        for i in range(nb_rt - 1, -1, -1):
            r = wp.tile_load(y_env, shape=(bs, 1), offset=(i * bs, 0))
            for k in range(i + 1, nb_rt):
                if mask[k, i] != dtype(0.0):
                    Lki = wp.tile_load(L_env, shape=(bs, bs), offset=(k * bs, i * bs))
                    xk = wp.tile_load(x_env, shape=(bs, 1), offset=(k * bs, 0))
                    wp.tile_matmul(wp.tile_transpose(Lki), xk, r, alpha=-1.0)
            Lii2 = wp.tile_load(L_env, shape=(bs, bs), offset=(i * bs, i * bs))
            wp.tile_upper_solve_inplace(wp.tile_transpose(Lii2), r)
            wp.tile_store(x_env, r, offset=(i * bs, 0))
        # Usability verdict (was a separate launch): the solution is usable
        # only if finite throughout; one lane scans it, the rest idle.
        if tid == 0:
            ok = int(1)
            for q in range(nb_rt * bs):
                v = x_env[q, 0]
                if wp.isnan(v) or wp.abs(v) > dtype(1.0e30):
                    ok = int(0)
            usable[env] = ok

    return sparse_block_cholesky_factor_solve_compact


class BlockCholeskySolverBatched:
    def __init__(
        self,
        max_num_equations: int,
        batch_size: int,
        block_size: int = 16,
        device=None,
        dtype=wp.float32,
    ):
        max_num_equations = ((max_num_equations + block_size - 1) // block_size) * block_size

        self.max_num_equations = max_num_equations
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype

        self.num_threads_per_block_factorize = 128
        self.num_threads_per_block_solve = 128 if block_size >= 32 else 64
        # Set below once the single-tile path is known to be the one taken; the
        # blocked walk keeps the 128 above.
        self.num_threads_per_block_single_tile = 128

        self.active_matrix_size_int = -1
        self.active_matrix_size_external = None

        self.cholesky_kernel_masked = create_blocked_cholesky_kernel_batched_masked(block_size, dtype)
        self.factor_solve_kernel_masked = create_blocked_cholesky_factor_solve_kernel_batched_masked(
            block_size, dtype
        )
        # March-compaction variant: same factor+solve over a compacted env list.
        self.factor_solve_kernel_masked_compact = (
            create_blocked_cholesky_factor_solve_kernel_batched_masked_compact(block_size, dtype)
        )
        # One tile covers the whole matrix: take the single-tile path, which
        # skips the blocked walk and keeps L on chip between factor and solve.
        self.single_tile_factor_solve_masked = None
        if max_num_equations == block_size:
            self.single_tile_factor_solve_masked = create_single_tile_cholesky_factor_solve_masked(
                block_size, dtype
            )
            self.num_threads_per_block_single_tile = single_tile_cholesky_block_dim(block_size)
        self.solve_kernel_masked = create_blocked_cholesky_solve_kernel_batched_masked(block_size, dtype)

        self.L = wp.zeros(
            shape=(self.batch_size, self.max_num_equations, self.max_num_equations),
            dtype=self.dtype,
            device=self.device,
        )
        self.y = wp.zeros(
            shape=(self.batch_size, self.max_num_equations, 1),
            dtype=self.dtype,
            device=self.device,
        )

        self.active_matrix_size = wp.zeros(shape=(1,), dtype=int, device=self.device)

    def factorize_masked(self, A, num_active_equations: int, env_active):
        assert num_active_equations <= self.max_num_equations

        padded_n = ((num_active_equations + self.block_size - 1) // self.block_size) * self.block_size
        assert A.shape[0] == self.batch_size
        assert A.shape[1] == A.shape[2]
        assert A.shape[1] >= padded_n

        self.active_matrix_size.fill_(int(num_active_equations))
        self.active_matrix_size_external = None
        self.active_matrix_size_int = num_active_equations

        wp.launch_tiled(
            self.cholesky_kernel_masked,
            dim=self.batch_size,
            inputs=[A, self.L, self.active_matrix_size, env_active],
            block_dim=self.num_threads_per_block_factorize,
            device=self.device,
        )

    def factorize_and_solve_masked(self, A, rhs, result, num_active_equations: int, env_active):
        """`factorize_masked` then `solve_masked`, in one launch.

        Equivalent to calling the two in sequence; kept separate from them
        because the multi-rhs paths and the tests still factor without solving.
        """
        assert num_active_equations <= self.max_num_equations

        padded_n = ((num_active_equations + self.block_size - 1) // self.block_size) * self.block_size
        assert A.shape[0] == self.batch_size
        assert A.shape[1] == A.shape[2]
        assert A.shape[1] >= padded_n

        self.active_matrix_size.fill_(int(num_active_equations))
        self.active_matrix_size_external = None
        self.active_matrix_size_int = num_active_equations

        if self.single_tile_factor_solve_masked is not None:
            n = self.max_num_equations
            wp.launch_tiled(
                self.single_tile_factor_solve_masked,
                dim=self.batch_size,
                inputs=[
                    A,
                    self.L,
                    rhs.reshape((self.batch_size, n)),
                    result.reshape((self.batch_size, n)),
                    env_active,
                ],
                block_dim=self.num_threads_per_block_single_tile,
                device=self.device,
            )
            return

        wp.launch_tiled(
            self.factor_solve_kernel_masked,
            dim=self.batch_size,
            inputs=[A, self.L, rhs, result, self.y, self.active_matrix_size, env_active],
            block_dim=self.num_threads_per_block_factorize,
            device=self.device,
        )

    def factorize_and_solve_masked_compact(
        self, A, rhs, result, num_active_equations: int, env_active,
        active_map, active_count, active_dim: int,
    ):
        """`factorize_and_solve_masked` over a compacted env list of width
        `active_dim` (the blocked walk only -- the single-tile path is for
        tiny matrices that never take the compacted march tail)."""
        assert num_active_equations <= self.max_num_equations
        assert self.single_tile_factor_solve_masked is None, (
            "compacted Cholesky supports the blocked walk only"
        )
        self.active_matrix_size.fill_(int(num_active_equations))
        self.active_matrix_size_external = None
        self.active_matrix_size_int = num_active_equations
        wp.launch_tiled(
            self.factor_solve_kernel_masked_compact,
            dim=active_dim,
            inputs=[active_map, active_count, A, self.L, rhs, result, self.y,
                    self.active_matrix_size, env_active],
            block_dim=self.num_threads_per_block_factorize,
            device=self.device,
        )

    def factorize_and_solve_sparse(
        self, A, rhs, result, env_active, pair_patch, nb: int, bs: int, bodies_per_block: int,
        block_dim: int, usable, active_map=None, active_count=None, active_dim=None,
    ):
        """Block-sparse factor+solve over `nb` blocks of `bs` dofs, skipping
        zero blocks via the body-pair adjacency (fill-in tracked on device).
        Consumes `A` in place (it is reassembled every Newton iteration).
        With an active set, runs over the compacted env list instead."""
        self.active_matrix_size_int = nb * bs
        if active_map is None:
            k = create_sparse_block_cholesky(nb, bs, bodies_per_block, block_dim, self.dtype)
            wp.launch_tiled(k, dim=self.batch_size,
                            inputs=[A, self.L, rhs, result, self.y, env_active, pair_patch, nb, usable],
                            block_dim=block_dim, device=self.device)
        else:
            k = create_sparse_block_cholesky_compact(nb, bs, bodies_per_block, block_dim, self.dtype)
            wp.launch_tiled(k, dim=int(active_dim),
                            inputs=[active_map, active_count, A, self.L, rhs, result, self.y,
                                    env_active, pair_patch, nb, usable],
                            block_dim=block_dim, device=self.device)

    def solve_masked(self, rhs, result, env_active):
        if self.active_matrix_size_external is not None:
            matrix_size = self.active_matrix_size_external
        else:
            matrix_size = self.active_matrix_size

        wp.launch_tiled(
            self.solve_kernel_masked,
            dim=self.batch_size,
            inputs=[self.L, rhs, result, self.y, matrix_size, env_active],
            block_dim=self.num_threads_per_block_solve,
            device=self.device,
        )
