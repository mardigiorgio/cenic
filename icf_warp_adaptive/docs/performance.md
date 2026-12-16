# ICF Warp Performance

This is a running table recording ICF's compatibility with existing Newton
examples, as well as performance comparison relative to the mujoco solver.

Run one example interactively with

```shell
uv run run_newton_example.py <example>
```

and benchmark it against MuJoCo with

```shell
uv run benchmark_newton.py --example <example>
```

Each example has a different default number of worlds. For examples that support
the `--world-count` flag, benchmark against MuJoCo at a higher world-count with

```shell
uv run benchmark_newton.py --example <example> --world-count 1024
```

Examples are grouped and ordered as they appear in Newton's `README.md`.

## Basic

| Example | ICF works | Speed (vs MuJoCo) | Speed (1024 worlds) | Notes |
| :------ | :-------: | :---------------: | :-----------------: | ----: |
| `basic_pendulum` | :white_check_mark: | 1.40x | - | `--world-count` not supported. |
| `basic_urdf` | :white_check_mark: | 1.43x | 1.16x | |
| `basic_viewer` | - | - | - | No dynamics: doesn't use solver. |
| `basic_shapes` | :white_check_mark: | - | - | `mujoco` solver fails. |
| `basic_joints` | :white_check_mark: | 1.51x | - | `--world-count` not supported. |
| `basic_conveyor` | :white_check_mark: | - | - | `mujoco` solver fails. |
| `basic_heightfield` | :white_check_mark: | 1.59x | - | `--world-count` not supported. |
| `recording` | :x: | - | -  | ICF hits solver iteration limits.|
| `replay_viewer` | - | - | - | No dynamics: doesn't use solver. |
| `basic_plotting` | - | - | - | Designed for `mujoco` solver only. |
| `basic_dzhanibekov` | :white_check_mark: | 1.08x | - | `--world-count` not supported.|
| `basic_conveyor_forces` | :white_check_mark: | - | - | `mujoco` solver fails in our harness.|

## Robot

| Example | ICF works | Speed (vs MuJoCo) | Speed (1024 worlds) | Notes |
| :------ | :-------: | :---------------: | :-----------------: | ----: |
| `robot_cartpole` | :white_check_mark: | 1.44x | 1.28x | Default 100 worlds. |
| `robot_g1` | :white_check_mark: | 1.66x | 1.64x | Default 4 worlds. |
| `robot_h1` | :white_check_mark: | 1.29x | 1.04x | Default 4 worlds. |
| `robot_anymal_d` | :white_check_mark: | 1.45x | 1.35x | Default 8 worlds. |
| `robot_anymal_c_walk` | :white_check_mark: | 1.05x | - | `--world-count` not supported. |
| `robot_policy` | :white_check_mark: | 1.60x | - | `--world-count` not supported. |
| `robot_ur10` | :white_check_mark: | 0.83x | 0.71x | Default 100 worlds. |
| `robot_panda_hydro` | :white_check_mark: | 2.08x | - | Both solvers OOM at 1024 worlds. |
| `robot_allegro_hand` | :x: | - | - | Broken upstream: no solvers work. |

## Cable

ICF doesn't support cable simulation.

## Cloth

ICF doesn't support cloth simulation.

## Inverse Kinematics

| Example | ICF works | Speed (vs MuJoCo) | Speed (1024 worlds) | Notes |
| :------ | :-------: | :---------------: | :-----------------: | ----: |
| `ik_franka` | - | - | - | No dynamics. |
| `ik_h1` | - | - | - | No dynamics. |
| `ik_custom` | - | - | - | No dynamics. |
| `ik_cube_stacking` | :x: | - | - | Simulation runs, but planner seems to get stuck with ICF. |

## MPM

| Example | ICF works | Speed (vs MuJoCo) | Speed (1024 worlds) | Notes |
| :------ | :-------: | :---------------: | :-----------------: | ----: |
| `mpm_granular` | - | - | - | No rigid-body dynamics. |
| `mpm_anymal` | :x: | - | - | MPM particles phase through the floor. |
| `mpm_twoway_coupling` | :white_check_mark: | 1.00x | - | `--world-count` not supported. |
| `mpm_grain_rendering` | - | - | - | No rigid-body dynamics. |
| `mpm_multi_material` | - | - | - | No rigid-body dynamics. |
| `mpm_viscous` | - | - | - | No rigid-body dynamics. |
| `mpm_beam_twist` | - | - | - | No rigid-body dynamics. |
| `mpm_snow_ball` | - | - | - | No rigid-body dynamics. |

## Sensor

| Example | ICF works | Speed (vs MuJoCo) | Speed (1024 worlds) | Notes |
| :------ | :-------: | :---------------: | :-----------------: | ----: |
| `sensor_contact` | :white_check_mark: | 1.10x | - | `--world-count` not supported.  |
| `sensor_tiled_camera` | - | - | - | No physics. |
| `sensor_imu` | :white_check_mark: | 1.71x | - | `--world-count` not supported. |

## Selection

| Example | ICF works | Speed (vs MuJoCo) | Speed (1024 worlds) | Notes |
| :------ | :-------: | :---------------: | :-----------------: | ----: |
| `selection_cartpole` | :white_check_mark: | 1.34x | 1.14x | Default 16 worlds. |
| `selection_materials` | :white_check_mark: | 1.44x | 1.09x | Default 16 worlds. |
| `selection_articulations` | :white_check_mark: | 0.49x | 0.24x | ICF takes ~2x more iterations, allows ~10x less penetration. |
| `selection_multiple` | :white_check_mark: | 0.46x | 0.24x | Default 16 worlds. |

## DiffSim

ICF is not currently differentiable.

## Multi-Physics

| Example | ICF works | Speed (vs MuJoCo) | Speed (1024 worlds) | Notes |
| :------ | :-------: | :---------------: | :-----------------: | ----: |
| `softbody_gift` | - | - | - | No rigid-body dynamics. |
| `softbody_dropping_to_cloth` | - | - | - | No rigid-body dynamics. |
| `rigid_soft_contact` | :x: | - | - | Runs, but fails to produce deformation in the soft body. Same with `mujoco`. |
| `franka_cable_ik_pick_place` | :x: | - | - | `CouplingInterface` not implemented. |
| `mujoco_franka_vbd_cable_admm_solver` | :x: | - | - | `CouplingInterface` not implemented. |

## Contacts

| Example | ICF works | Speed (vs MuJoCo) | Speed (1024 worlds) | Notes |
| :------ | :-------: | :---------------: | :-----------------: | ----: |
| `nut_bolt_hydro` | :white_check_mark:| 1.33x | - | OOM at 1024 worlds. |
| `nut_bolt_sdf` |  :white_check_mark:| 1.40x | 1.29x | Measured with `--max-rigid-contact 256`; ICF drops contacts at the default 128. `mujoco` hits contact limits at 1024 worlds. |
| `brick_stacking` | :x: | - | - | Increasing `--max-rigid-contacts` helps, but contact still looks buggy. Possibly related to hydro representation. |
| `pyramid` | :x: | | | ICF hits memory limit. |
| `contacts_rj45_plug` | - | - | - | Uses XPBD exclusively. |
| `newton_cradle` | :white_check_mark: | 1.36x | - | `--world-count` not supported. |
| `balance_bird` | :white_check_mark: | 1.21x | - | `--world-count` not supported. |
| `domino_spiral` | :white_check_mark: | 0.64x | - | `--world-count` not supported, needs `--max-rigid-contact 256`. ICF takes ~2x more iterations than MuJoCo, but allows far less penetration. |

## Softbody

| Example | ICF works | Speed (vs MuJoCo) | Speed (1024 worlds) | Notes |
| :------ | :-------: | :---------------: | :-----------------: | ----: |
| `softbody_hanging` | - | - | - | No rigid-body dynamics. |
| `softbody_franka` | :white_check_mark: | - | - | `mujoco` solver fails. |

## Kamino

Not applicable to ICF.
