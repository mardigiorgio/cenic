# ICF Warp

A [Warp](https://nvidia.github.io/warp/stable/) GPU implementation of **ICF**
(Irrotational Contact Fields,
[Castro et al. 2023](https://arxiv.org/abs/2312.03908)), packaged as a solver
backend for [Newton](https://github.com/newton-physics/newton).

ICF is a convex, compliant-contact formulation and the successor to SAP
([Castro et al. 2021](https://arxiv.org/abs/2110.10107)). It groups contacts into
per-body-pair *patches* and stores one 6xnv body-frame Jacobian per body rather
than a 3xnv Jacobian per contact, does all contact math in the world frame with a
lagged Hunt & Crossley model, and uses an O(bodies + pairs) exact line search.

## Install

Requires a CUDA GPU: the solve runs under CUDA graph conditionals, which have no
CPU fallback.

```shell
uv sync                    # solver + Newton + pytest
uv sync --extra examples   # also the GL viewer, ONNX policies, asset download
```

That is the whole setup. Newton, mujoco-warp and pytest are ordinary
dependencies, so nothing needs to be checked out alongside this repository.

## Run an example

Any rigid-body Newton example can be stepped by ICF or by one of Newton's own
solvers, without modifying the example:

```shell
uv run python run_newton_example.py robot_cartpole
uv run python run_newton_example.py robot_cartpole --solver mujoco
uv run python run_newton_example.py --list
```

See [docs/examples.md](docs/examples.md) for flags, viewer controls, and which
examples are in scope.

## Benchmark against Newton's solvers

```shell
uv run python benchmark_newton.py --example robot_cartpole --solvers icf,mujoco
```

```
solver              worlds    steps/s   ms/step    median   solver mem
----------------------------------------------------------------------
icf                    100      466.8     2.142     2.104      1.4 MiB
mujoco                 100      649.1     1.541     1.415          n/a
```

Both solvers run under the example's own CUDA graph capture, so this is
like-for-like. See [docs/benchmarking.md](docs/benchmarking.md) for the caveats.

## Benchmark scalability against MjWarp

```shell
uv run python scaling_benchmark.py
```

Runs the benchmark script across a range of examples and world counts, writing
profiling results to `docs/scaling`.

## Test

```shell
uv run pytest
```

## Documentation

- [docs/examples.md](docs/examples.md) — running and interacting with examples
- [docs/benchmarking.md](docs/benchmarking.md) — comparing against Newton solvers
- [docs/icf.md](docs/icf.md) — frames, units and the spatial-vector convention
  (Newton's own, `[linear; angular]` about each body's COM), the objective the
  solver minimizes, and the Newton loop
- [docs/performance.md](docs/performance.md) — per-example compatibility and speed

## Layout

```
icf_warp/                the solver  (flat; imports run strictly downward)
  __init__.py            public API: SolverICF, IcfParams
  solver.py              SolverICF: the newton.solvers.SolverBase entry point
  params.py              every solver default, in one frozen dataclass
  integrate.py           semi-implicit position integration
  reactions.py           State.body_qdd / body_parent_f for force + IMU sensors
  patches.py             groups contacts into per-body-pair patches
  solve.py               the Newton solve with exact line search
  kernels*.py            contact / per-dof / Newton-loop / line-search kernels
  contact_law.py         discrete Hunt & Crossley normal law
  contact_material.py    per-shape friction lookup and pair combination
  free_motion.py         articulated free motion, Jacobians, H = J^T M J
  dynamics_matrix.py     per-env dynamics matrix A = H + diag(armature)
  mobilizer.py           joint-type kinematics
  spatial.py             spatial-vector algebra
  model_types.py         Newton accessor shims and the PD-target gather
  model_maps.py          host-side index maps derived from a newton.Model
  linalg.py              dense-solve kernels
  blocked_cholesky.py    batched blocked Cholesky
  copy_kernels.py        grouped copies and clears (copy_many / zero_many)
run_newton_example.py    run any Newton example under any solver
benchmark_newton.py      timed ICF-vs-Newton comparison
scaling_benchmark.py     the same sweep across worlds/examples
tests/
```

## IsaacLab Integration

Since it's based on NVIDIA Newton, ICF Warp is compatible with IsaacLab for
training RL policies. See [this IsaacLab
fork](https://github.com/vincekurtz/IsaacLab_icf) for details.