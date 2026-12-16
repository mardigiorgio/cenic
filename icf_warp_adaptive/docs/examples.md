# Running examples

`run_newton_example.py` runs any rigid-body Newton example under ICF or under one
of Newton's own solvers. The example itself is unmodified: the runner swaps the
solver class before the example constructs it.

```shell
uv run python run_newton_example.py <example> [options] [example options]
uv run python run_newton_example.py --list        # all 93 example names
```

## Options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--solver` | `icf` | `icf`, `mujoco`, `xpbd`, `featherstone`, `semi_implicit` |
| `--max-rigid-contact` | `128` | ICF per-world rigid-contact capacity |
| `--max-iterations` | solver default | ICF Newton iteration cap |
| `--list` | | Print example names and exit |

Anything else is forwarded to the example's own parser, so `--viewer`,
`--num-frames`, `--num-worlds`, `--world-count` and `--device` work as they do
when running a Newton example directly:

```shell
uv run python run_newton_example.py robot_g1 --viewer gl --num-worlds 16
uv run python run_newton_example.py pyramid --viewer null --num-frames 200
uv run python run_newton_example.py robot_cartpole --solver mujoco --device cuda:0
```

`--max-rigid-contact` is the one to raise if a contact-rich scene misbehaves: it
is a per-world capacity, and contacts beyond it are dropped.

## Interacting with a running example

`--viewer gl` opens Newton's OpenGL viewer (needs `uv sync --extra examples`).
Its controls, as listed in the viewer's own `H` panel:

| Input | Action |
| --- | --- |
| `W` `A` `S` `D` | Move camera |
| `Q` / `E` | Pan up / down |
| Left click-drag | Look around |
| Right click-drag | Pick and drag objects |
| Middle click-drag | Orbit |
| Shift + middle | Pan |
| Ctrl + middle, or scroll | Dolly |
| Ctrl + scroll | FOV zoom |
| `Space` | Pause / resume |
| `.` | Step one frame while paused |
| `H` | Toggle the UI |
| `F` | Frame the camera on the model |
| `Esc` | Quit |

Right-click dragging a body is the quickest way to see the contact behavior:
grab an object and drag it into a pile.

`--viewer null` runs headless, which is what benchmarking uses.

## What is in scope

ICF is a rigid-body articulation solver. Examples built on it work: pendulums,
cartpoles, robot arms and quadrupeds, rigid contact scenes. Examples whose
physics is not rigid-body articulation do not, and are not expected to:
cloth, MPM, deformable/VBD, and cable examples, plus `kamino_*` (a
maximal-coordinate solver) and the viewer-only examples.

## Graph capture

Examples capture their step in a CUDA graph and replay it, and ICF is driven that
way exactly like SolverMuJoCo — `SolverICF` only records
`wp.capture_while` conditional nodes and never opens a capture of
its own, so it nests correctly inside the example's.

There is no flag to turn capture off; the runner always drives the example the
way the example itself does.
