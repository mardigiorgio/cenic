# Benchmarking against Newton's solvers

`benchmark_newton.py` runs one Newton example under several solvers and prints a
comparison table.

```shell
uv run python benchmark_newton.py --example robot_cartpole --solvers icf,mujoco
uv run python benchmark_newton.py --example basic_shapes --solvers icf,mujoco,xpbd
```

```
example=robot_cartpole  frames=200  warmup=20  mode=graph-captured
solver              worlds    steps/s   ms/step    median   solver mem
----------------------------------------------------------------------
icf                    100      466.8     2.142     2.104      1.4 MiB
mujoco                 100      649.1     1.541     1.415          n/a

relative to icf:
  mujoco             1.39x
```

## Options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--example` | `pyramid` | Any example name (`run_newton_example.py --list`) |
| `--solvers` | `icf,mujoco` | Comma list: `icf`, `mujoco`, `xpbd`, `featherstone`, `semi_implicit` |
| `--frames` | `200` | Timed steps |
| `--warmup` | `20` | Untimed steps first |
| `--max-rigid-contact` | `128` | ICF per-world contact capacity |

Unrecognized flags go to the example (`--num-worlds`, `--device`, ...). The
viewer is forced to `null` unless you pass `--viewer` yourself.

## Reading the numbers

Each solver gets a **freshly built copy of the example**, so the model, world
count and timestep are identical and the solver class is the only difference.
Timing is wall-clock across `--frames` steps after `--warmup` untimed steps,
which absorb kernel compilation and CUDA graph capture, with a device
synchronize around the timed region. `ms/step` is the mean and `median` the
per-step median; a large gap between them means a few steps dominated the run.

**All solvers run under the example's own CUDA graph capture**, ICF included, so
the comparison is like-for-like. `SolverICF` is capturable because it only
records `wp.capture_while` conditional nodes and never opens a
capture of its own. Capture cannot be turned off from the benchmark.

The numbers are end-to-end: collision, integration and the example's own control
logic are all inside the timed step.

`solver mem` is the total of the solver's own constraint and solve buffers, via
`SolverICF.report_buffer_bytes()`. Newton's solvers do not expose an equivalent,
so they show `n/a`; it is not zero.

## Scaling

Per-step cost is dominated by fixed overhead on small scenes, so a one-world
example measures launch overhead more than solver throughput. Push the world
count up to see the solvers separate:

```shell
uv run python benchmark_newton.py --example robot_cartpole \
    --solvers icf,mujoco --num-worlds 1024
```

Watch out for capacity limits. ICF sizes a dense per-environment Hessian, so
memory grows with worlds *and* with DOFs per world. Large examples can exhaust a
consumer GPU: `pyramid` at its default 4200 boxes tries to allocate ~5 GB of
contact buffers and fails on a 12 GB card under **both** ICF and MuJoCo. Shrink
such scenes with the example's own flags:

```shell
uv run python benchmark_newton.py --example pyramid --solvers icf,mujoco \
    --num-pyramids 1 --pyramid-size 3
```

## When a solver fails

A solver that raises is reported as `FAILED` with its exception and the sweep
continues, so one unsupported combination does not lose the rest of the table.
This is common and usually not an ICF problem: mujoco-warp raises `KeyError: 9`
on `basic_shapes`, for instance, because it does not handle one of that scene's
shape types.
