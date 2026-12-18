# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for task geometry, reset isolation and credit. No policy or simulator steps."""

import os
from types import SimpleNamespace as NS

import gymnasium as gym
import pytest
import torch

from isaaclab_tasks.contrib.trossen_lbm import common, fruit, pour, table, utensils


class Scene(dict):
    def __init__(self, n):
        super().__init__()
        self.env_origins = torch.zeros(n, 3)
        self.sensors = {}

    def body(self, name, xyz, q=common.IDENTITY):
        n = len(self.env_origins)
        self[name] = NS(
            data=NS(
                root_pos_w=NS(torch=torch.tensor(xyz, dtype=torch.float32).repeat(n, 1)),
                root_quat_w=NS(torch=torch.tensor(q, dtype=torch.float32).repeat(n, 1)),
                root_lin_vel_w=NS(torch=torch.zeros((n, 3))),
                root_ang_vel_w=NS(torch=torch.zeros((n, 3))),
            )
        )

    def contact(self, name, active=True):
        f = torch.zeros(len(self.env_origins), 2, 1, 3)
        if active:
            f[:, 0, 0, 0], f[:, 1, 0, 0] = 1.0, -1.0
        self.sensors[name] = NS(data=NS(force_matrix_w=NS(torch=f)))


def fixture(n=1):
    grip = NS(
        _closed=torch.zeros(n, 1, dtype=torch.bool),
        raw_actions=torch.ones(n, 1),
        cfg=NS(binary_latch=0.65, binary_latch_close=0.45),
    )
    return NS(
        num_envs=n,
        device="cpu",
        step_dt=1 / 30,
        scene=Scene(n),
        extras={},
        reset_terminated=torch.zeros(n, dtype=torch.bool),
        reset_time_outs=torch.zeros(n, dtype=torch.bool),
        action_manager=NS(get_term=lambda name: grip),
    )


@pytest.mark.parametrize("name", ["PourHang", "UtensilSort", "FruitTransfer"])
def test_registered(name):
    for suffix in ("", "-Play"):
        spec = gym.spec(f"IsaacContrib-{name}-Trossen{suffix}-v0")
        assert spec.kwargs["env_cfg_entry_point"].endswith(name + "EnvCfg" + suffix.removeprefix("-"))


@pytest.mark.skipif(os.getenv("S2R_RIG_PROFILE") != "slow", reason="source the hardware profile for config checks")
@pytest.mark.parametrize("task", [pour.PourHangEnvCfg, utensils.UtensilSortEnvCfg, fruit.FruitTransferEnvCfg])
def test_reset_and_period(monkeypatch, task):
    monkeypatch.setenv("LBM_SUBSTEPS", "30")
    cfg = task()
    assert cfg.sim.dt * cfg.decimation == pytest.approx(1 / 30)
    assert cfg.decimation == 30 and cfg.curriculum is None
    assert cfg.actions.gripper_action.binary and cfg.actions.arm_action.cmd_brake
    assert not cfg.observations.policy.enable_corruption
    events = {k for k, v in vars(cfg.events).items() if v is not None and v.mode == "reset"}
    assert events == {"reset_all"}
    assert cfg.events.reset_all.func is common.mdp.reset_scene_to_default
    assert {k for k, v in vars(cfg.terminations).items() if v is not None} == {
        "time_out",
        "robot_abnormal",
        "physics_diverged",
        "command_fault",
    }
    monkeypatch.setenv("LBM_SUBSTEPS", "14")
    with pytest.raises(ValueError, match="multiple of 3"):
        task()


def test_interpolated_rim_crossing():
    z = pour.RIM
    before = torch.tensor([[0, 0, z - 0.02], [0.04, 0, z - 0.02], [0.0, 0, z + 0.01], [0.0, 0, z]])
    after = torch.tensor([[0.04, 0, z + 0.02], [0.04, 0, z + 0.02], [0, 0, z + 0.02], [0, 0, z - 0.01]])
    assert pour.rim_passage(before, after, True).tolist() == [True, False, False, False]
    assert pour.rim_passage(before, after, False).tolist() == [False, False, False, True]


def test_partial_reset_isolated():
    env = fixture(2)
    term = common.EpisodeTerm(None, env)
    term.peak("best", torch.tensor([1.0, 2.0]))
    term.consecutive("frames", torch.tensor([True, True]))
    term.latch("lift", torch.tensor([True, True]))
    term.reset(torch.tensor([1]))
    assert term.peak("best", torch.tensor([0.5, 1.0])).tolist() == [0, 1]
    assert term.state["frames"].tolist() == [1, 0]
    assert term.state["lift"].tolist() == [True, False]


def test_bin_tests_tips_not_just_origins():
    env = fixture(4)
    env.scene.body("bin", [0, 0, 0])
    env.scene.body("utensil", [0.05, 0, 0])
    # The origin is inside in all cases. An off-centre head, an across-bin
    # orientation and a tool resting on the lip must each fail.
    env.scene["utensil"].data.root_pos_w.torch[1, 0] = 0
    env.scene["utensil"].data.root_quat_w.torch[2] = torch.tensor(table.QUARTER_TURN)
    env.scene["utensil"].data.root_pos_w.torch[3, 2] = 0.041
    for mesh in ("fork", "spoon"):
        inside, _ = table.in_bin(env, "utensil", mesh, "bin")
        assert inside.tolist() == [True, False, False, False]


def test_clamp_requires_both_pads_and_opposed_forces():
    env = fixture(4)
    env.scene.contact("grasp")
    f = env.scene.sensors["grasp"].data.force_matrix_w.torch
    f[1, 1] *= -1
    f[2, 0] = 0
    f[3] = f[3].roll(1, dims=-1)
    pts = torch.tensor([[[0.02, 0, 0], [-0.02, 0, 0]]]).repeat(4, 1, 1)
    assert table.clamp(env, "grasp", pts).tolist() == [True, False, False, False]


def test_transfer_requires_loaded_exit_entry_and_retention(monkeypatch):
    env = fixture(4)
    scene = env.scene
    scene.body("object", [0, 0, 0.30], [1, 0, 0, 0])
    scene.body("kiwi", [0, 0, 0.255])
    scene.body("receiver", [0, 0, common.TABLE])
    scene.contact("fruit_table", False)
    scene.contact("pad_fruit", False)
    scene.contact("fruit_receiver", False)
    grasp = NS(current=torch.tensor([1.0, 0.0, 1.0, 1.0]))
    env.reward_manager = NS(get_term_cfg=lambda _: NS(func=grasp))
    monkeypatch.setattr(pour.hang, "mug_clearance", lambda _: torch.ones(4) * 0.10)
    monkeypatch.setattr(
        pour.rig_pick, "pad_positions", lambda _: torch.tensor([[[0.04, 0, 0.08], [0.035, 0, 0.08]]]).repeat(4, 1, 1)
    )
    term = pour.PourLift(None, env)
    term(env)
    assert torch.equal(term(env), torch.zeros(4))  # no income for holding inverted
    scene["kiwi"].data.root_pos_w.torch[:, 2] = 0.17
    scene["kiwi"].data.root_pos_w.torch[2, 0] = 0.09
    term(env)
    scene["kiwi"].data.root_pos_w.torch[:, 2] = 0.065
    scene["kiwi"].data.root_pos_w.torch[2, 0] = 0
    scene.contact("fruit_receiver")
    scene.sensors["fruit_receiver"].data.force_matrix_w.torch[3] = 0
    for _ in range(8):
        term(env)
    assert not term.ready.any()
    term(env)
    assert term.ready.tolist() == [True, False, False, False]
    assert term.current.tolist() == [1, 0, 0, 0]
    scene["kiwi"].data.root_pos_w.torch[0, 0] = 0.12
    term(env)
    assert not term.ready.any() and not term.current.any()


def test_sort_requires_both_extractions_and_withdrawal(monkeypatch):
    env = fixture(3)
    env.scene.body("cup", [0, 0, common.TABLE])
    monkeypatch.setattr(
        utensils, "pads", lambda _: torch.tensor([[[0.0, 0.0, 0.40], [0.03, 0.0, 0.40]]]).repeat(3, 1, 1)
    )
    term = utensils.SortReward(None, env)
    for kind, obj, contact in utensils.TOOLS:
        env.scene.body(obj, [0.05, 0, 0.05])
        env.scene.body(kind + "_bin", [0, 0, 0.07])
        env.scene.contact(contact, False)
        env.scene.contact(kind + "_inside")
        term.buffer(kind + "_clear", torch.bool).fill_(True)
    term.state["fork_clear"][1] = False
    for _ in range(28):
        term(env)
    assert not term.sample[:, -1].any()
    env.action_manager.get_term("gripper_action")._closed[2] = True
    term(env)
    assert term.sample[:, -1].tolist() == [1, 0, 0]
    env.scene["spoon"].data.root_pos_w.torch[:, 0] = 0.3
    term(env)
    assert not term.sample[:, -1].any()


def test_fruit_requires_rolling_and_rejects_direct_contact(monkeypatch):
    env = fixture(3)
    env.scene.body("object", [0, 0, fruit.BOARD_Z], table.QUARTER_TURN)
    env.scene.body("target", [0, 0, 0.07])
    env.scene.body("support", [0, 0.2, 0.07])
    monkeypatch.setattr(fruit, "finger_axis", lambda _: torch.tensor([[0.0, -1.0, 0.0]]).repeat(3, 1))
    env.scene.contact("board_support")
    env.scene.contact("direct", False)
    env.scene.contact("pad_object_contact", False)
    env.scene.sensors["direct"].data.force_matrix_w.torch[2] = 1
    monkeypatch.setattr(fruit, "pads", lambda _: torch.tensor([[[0.0, 0.0, 0.40], [0.03, 0.0, 0.40]]]).repeat(3, 1, 1))
    term = fruit.TransferReward(None, env)
    for name, mesh, dx in fruit.FRUIT:
        env.scene.body(name, [dx, 0, 0.07], fruit.REST[mesh][1])
        env.scene.contact(name + "_bin")
        term.buffer(name + "_rolled", torch.bool).fill_(True)
    term.state["kiwi_rolled"][1] = False
    for _ in range(26):
        term(env)
    assert term.sample[:, -1].tolist() == [1, 0, 0]
    env.scene["apple1"].data.root_pos_w.torch[:, 0] = 0.3
    term(env)
    assert not term.sample[:, -1].any()


def test_only_straddling_pads_get_the_full_handle_bonus():
    centres = torch.zeros(4, 3)
    direction = torch.tensor([[0.0, 0.0, 1.0]]).repeat(4, 1)
    pts = torch.tensor(
        [
            [[0.021, 0, 0], [-0.021, 0, 0]],
            [[0.001, 0, 0], [-0.001, 0, 0]],
            [[0.045, 0, 0], [0.003, 0, 0]],
            [[0, 0, 0.021], [0, 0, -0.021]],
        ]
    )
    distance, score, between = utensils.handle_alignment(pts, centres, direction)
    assert distance[0] == distance[1] == 0
    assert score[0] > score[1:].max()
    assert between.tolist() == [1, 0, 0, 0]


def test_aim_dominates_inverting_high_above_the_table():
    score = pour.pour_alignment(
        torch.tensor([0.0, 0.0, 0.5, 0.0]),
        torch.deg2rad(torch.tensor([80.0, 120.0, 140.0, 120.0])),
        torch.tensor([1.0, 1.0, 1.0, 0.0]),
    )
    assert score[1] > score[0] > score[2]
    assert score[1] > score[3]


def test_shallow_pinch_preferred_to_pressing_the_payload(monkeypatch):
    monkeypatch.setattr(pour.hang, "rim_alignment", lambda *args: torch.ones(2))
    monkeypatch.setattr(
        pour.rig_pick,
        "pad_positions",
        lambda _: torch.tensor([[[0.04, 0, 0.08], [0.035, 0, 0.08]], [[0.04, 0, 0.05], [0.035, 0, 0.05]]]),
    )
    high, deep = pour.upper_rim(None, pour.RIM, 0.04)
    assert high > 2 * deep


def test_comparison_checks_matching_inputs_and_separates_faults():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[6]
    spec = importlib.util.spec_from_file_location("compare", root / "scripts/probes/compare_lbm_results.py")
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)
    row = dict(
        task="PourHang",
        seed=3,
        worlds=5,
        steps=960,
        checkpoint_sha256="a",
        initial_pose_sha256="b",
        geometry_sha256="c",
        mass_kg={"object": 0.0697},
        sampled=False,
        full_episode=True,
        solver="icf",
        motion_audit={"passed": False},
        metrics={},
        successes=2,
        faults=1,
        outcomes="++--!",
        motion={"physics_dt": 1 / 450, "decimation": 15, "period_s": 1 / 30},
    )
    other = dict(row, outcomes="!-++-", motion={"physics_dt": 1 / 900, "decimation": 30, "period_s": 1 / 30})
    tally = compare.compare(row, other)
    assert (tally["success_to_miss"], tally["miss_to_success"], tally["either_fault"]) == (1, 2, 2)
    for field in (
        "seed",
        "steps",
        "worlds",
        "initial_pose_sha256",
        "geometry_sha256",
        "checkpoint_sha256",
        "sampled",
        "full_episode",
        "mass_kg",
    ):
        with pytest.raises(ValueError):
            compare.compare(row, dict(other, **{field: not other[field]}))


def test_support_requires_insertion_below_the_short_edge():
    outward = torch.tensor([[0.0, 1.0, 0.0]]).repeat(4, 1)
    forward = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]])
    here = torch.tensor([[0.145, 0.0, -0.02], [0.145, 0.0, -0.02], [0.112, 0.0, -0.02], [0.112, 0.0, 0.02]])
    access, insertion, under = fruit.edge_access(here, forward, outward)
    assert access[0] > access[1]
    assert insertion[2] > insertion[0] and insertion[3] == 0
    assert under.tolist() == [False, False, True, False]
    # A near miss just outside the edge has no leverage yet, but moving
    # below the lip is already useful. Hovering over the deck never is.
    score = fruit.underside_proximity(here)
    assert score[2] > score[0] > 0 and score[3] == 0


def test_rack_and_transfer_share_the_oxo_mesh():
    import numpy as np

    from pxr import Gf, Usd, UsdGeom

    from isaaclab_tasks.contrib.trossen_lbm import oxo
    from isaaclab_tasks.contrib.trossen_plate_rack import trossen_plate_rack_env_cfg as rack

    scene = rack.BoardRackSceneCfg(num_envs=1, env_spacing=2.5)
    assert scene.object.spawn.usd_path == oxo.UPRIGHT_USD
    assert scene.object.spawn.physics_material.dynamic_friction == common.FRICTION["board"]
    for sensor in (scene.pad_object_contact, scene.pad_left_contact, scene.pad_right_contact, scene.arm_body_contact):
        assert sensor.filter_shape_prim_expr == ["{ENV_REGEX_NS}/Object/collisions_.*/.*"]
    stage = Usd.Stage.Open(oxo.UPRIGHT_USD)
    root = stage.GetDefaultPrim()
    assert root.GetAttribute("physics:mass").Get() == pytest.approx(oxo.MASS_KG)
    assert np.allclose(root.GetAttribute("physics:centerOfMass").Get(), 0)
    mesh = stage.GetPrimAtPath("/Item/collisions_body/mesh")
    assert any(p.layer.realPath == str(common.ASSETS / "board.usda") for p in mesh.GetPrimStack())
    points = np.array(mesh.GetAttribute("points").Get())
    matrix = np.array(UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    vertices = points @ matrix[:3, :3] + matrix[3, :3]
    np.testing.assert_allclose(vertices, points[:, [1, 2, 0]] - [0, 0.00638, 0], atol=1e-7)
    np.testing.assert_allclose(np.ptp(vertices, axis=0), rack.BOARD_SIZE, atol=1e-7)
    np.testing.assert_allclose(vertices.max(0) + vertices.min(0), 0, atol=1e-5)
    # The same principal moments must rotate with the board.
    axes = root.GetAttribute("physics:principalAxes").Get()
    rotation = np.array(Gf.Matrix3f(axes))
    inertia = np.diag(root.GetAttribute("physics:diagonalInertia").Get())
    np.testing.assert_allclose(rotation.T @ inertia @ rotation, np.diag([0.00041, 0.00121, 0.00080]), atol=1e-9)
    held = rack.board_held_starts()
    assert held[-1]["pose"]["follower_left_left_carriage_joint"] == 0.044
    assert held[-1]["object_pose"][2] == pytest.approx(rack.BOARD_SPAWN[2] - 0.001, abs=0.0001)
    assert held[0]["pose"]["follower_left_left_carriage_joint"] == pytest.approx(oxo.THICKNESS / 2, abs=0.00025)


def test_fruit_rewards_shallow_insertion_over_edge_pushing():
    outward = torch.tensor([[0.0, 1.0, 0.0]]).repeat(3, 1)
    forward = torch.tensor([[0.0, -1.0, 0.0], [0.0, -0.8, -0.6], [0.0, -1.0, 0.0]])
    here = torch.tensor([[0.112, 0, -0.026], [0.112, 0, -0.026], [0.131, 0, -0.026]])
    access, insertion, under = fruit.edge_access(here, forward, outward)
    lift = fruit.leverage(here, -(forward * outward).sum(dim=1))
    assert lift[0] > 2 * lift[1:].amax()
    assert insertion[0] > insertion[2] and access[0] > access[1]
    assert under.all()


def test_sort_approach_does_not_pay_twice_for_sweeping_the_handles():
    first, second = utensils.approach_quality(
        torch.tensor([12, 45, 12, 42]),
        torch.tensor([45, 12, 42, 12]),
        torch.tensor([0, 0, 1, 0]),
        torch.tensor([0, 0, 0, 1]),
    )
    assert first.tolist() == [45, 45, 42, 42]
    assert second.tolist() == [0, 0, 42, 42]


def test_sort_requires_grasp_in_the_mug_and_sustained_contact():
    env = fixture(4)
    env.action_manager.get_term("gripper_action")._closed[:] = True
    env.scene.body("cup", [0, 0, common.TABLE])
    # Two legitimate pickups, a tool on the table, and a tool in a tipped mug.
    env.scene.body("object", [0, 0, 0.186], (0.0, -(2**-0.5), 0.0, 2**-0.5))
    pos, _ = common.pose(env, "object")
    pos[2, 0] = 0.11
    env.scene.body("fork_bin", [0.15, 0, 0.07])
    env.scene.contact("pad_object_contact")
    env.scene.contact("fork_inside", False)
    term = utensils.SortReward(None, env)
    lever = torch.tensor([[0.008, 0, 0], [-0.008, 0, 0]])
    upright = torch.tensor([True, True, True, False])
    for t in range(9):
        if t == 4:
            env.scene.sensors["pad_object_contact"].data.force_matrix_w.torch[1] = 0
        if t == 7:
            pos[:, 2] += 0.14
            env.scene.sensors["pad_object_contact"].data.force_matrix_w.torch[1, :, 0, 0] = torch.tensor([1.0, -1.0])
        term.score(
            env,
            pos[:, None] + lever,
            *utensils.TOOLS[0],
            common.pose(env, "cup")[0],
            upright,
            torch.ones(4),
            ~env.reset_terminated,
        )
    assert term.state["fork_clear"].tolist() == [True, False, False, False]


def test_open_or_wedged_fingers_cannot_establish_utensil_purchase():
    env = fixture(4)
    env.scene.contact("grasp")
    grip = env.action_manager.get_term("gripper_action")
    grip._closed[:, 0] = torch.tensor([True, False, True, True])
    pts = torch.tensor([[[0.008, 0, 0], [-0.008, 0, 0]]]).repeat(4, 1, 1)
    pts[2, :, 0] = torch.tensor([0.021, -0.021])
    distance = torch.tensor([0.001, 0.001, 0.001, 0.055])
    assert utensils.handle_grip(env, "grasp", pts, distance).tolist() == [True, False, False, False]
    grip._closed.zero_()
    grip.raw_actions[:, 0] = torch.tensor([0.3, 0.0, -0.3, -0.45])
    close = utensils.closing_quality(env, torch.tensor([1.0, 1.0, 1.0, 0.0]))
    assert close[2] > close[1] > close[0] > 0 and close[3] == 0
    assert not grip._closed.any()


def test_fork_has_three_open_gaps_between_its_four_tines():
    import numpy as np

    from pxr import Usd

    stage = Usd.Stage.Open(str(common.ASSETS / "fork.usda"))
    previous = None
    for i in range(4):
        mesh = stage.GetPrimAtPath(f"/Item/collisions_tine_{i}/mesh")
        pts = np.array(mesh.GetAttribute("points").Get())
        assert pts[:, 0].min() < -0.147
        if previous is not None:
            assert pts[:, 1].min() - previous > 0.0025
        previous = pts[:, 1].max()


@pytest.fixture
def settling():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[6]
    spec = importlib.util.spec_from_file_location("settling", root / "scripts/probes/compare_lbm_settling.py")
    settling = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(settling)
    return settling


def test_settling_window_and_paired_repetitions(settling):
    import numpy as np

    assert settling.window(180, None) == slice(150, 180)
    assert settling.window(180, 1) == slice(30, 60)
    for t in (-1, 6):
        with pytest.raises(ValueError):
            settling.window(180, t)
    # The two worlds have different origins. Only compare within a world,
    # counting each unordered pair of distinct trials exactly once.
    rows = [dict(solver="icf", K=k) for k in (3, 15, 3, 15)]
    positions = [{"fork": np.array([[x, 0, 0], [1000 + x, 0, 0]])} for x in (0, 10, 2, 12)]
    first, cross, last = settling.matched_positions(rows, positions)
    assert first["pairs"] == [(0, 2)]
    assert last["pairs"] == [(1, 3)]
    assert last["fork"]["median"] == 2
    assert len(cross["pairs"]) == 4
    assert cross["fork"]["median"] == 10
    assert cross["fork"]["fraction_over_10mm"] == 0.25


def test_settling_uses_each_world_own_mean_and_physical_units(settling):
    import numpy as np

    states = np.zeros((30, 3, 13))
    states[:, :, 6] = 1
    states[:, :, 1] = [0.12, -1.4, 0.5]
    states[::2, :, 0] = 0.002
    states[:, :, 7] = 0.012
    result, _ = settling.residuals(states, [0.045, 0, 0])
    assert result["speed_mm_s"]["median"] == pytest.approx(12)
    assert result["position_mm"]["median"] == pytest.approx(1)
    # A rotating utensil can have a motionless root and a moving tip.
    states[:, :, 0] = states[:, :, 7] = 0
    states[::2, :, 5:7] = [1, 0]
    result, _ = settling.residuals(states, [0.045, 0, 0])
    assert result["speed_mm_s"]["max"] == 0
    assert result["position_mm"]["median"] == pytest.approx(45)


def test_newton_keeps_the_gripping_surfaces_and_rolling_hulls():
    from pxr import Usd, UsdGeom

    for name in ("fork", "spoon", "board", "kiwi", "apple"):
        stage = Usd.Stage.Open(str(common.ASSETS / f"{name}.usda"))
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                cap = prim.GetAttribute("newton:maxHullVertices")
                assert len(UsdGeom.Mesh(prim).GetPointsAttr().Get()) <= (cap.Get() if cap else 64)


def test_hull_check_detects_a_cut_corner_without_relying_on_vertex_count():
    import itertools

    import numpy as np

    from isaaclab_tasks.contrib.trossen_lbm.geometry import outside_distance

    cube = 0.01 * np.array(list(itertools.product([0.0, 1.0], repeat=3)))
    cut = cube.copy()
    cut[-1] = [0.01, 0.01, 0.009]
    assert outside_distance(cut, cube) < 1e-9
    assert outside_distance(cube, cut) > 0.0009
    assert outside_distance(cube, cube[::-1]) < 1e-9


def test_an_oblique_load_under_the_board_scores_above_glancing_contact():
    outward = torch.tensor([[0.0, 1.0, 0.0]]).repeat(4, 1)
    forward = torch.tensor([[0.0, -0.75, -0.66]]).repeat(4, 1)
    here = torch.tensor([[0.108, 0.0, -0.064], [0.129, 0.0, -0.024], [0.108, 0.0, 0.006], [0.108, 0.0, -0.103]])
    _, insertion, under = fruit.edge_access(here, forward, outward)
    assert insertion[0] > 5 * insertion[1] > 0
    assert under.tolist() == [True, True, False, False]
    assert insertion[2:].sum() == 0
    pivot = fruit.pivot_quality(
        torch.tensor([0.025, 0.025, 0.025, 0.0]),
        torch.tensor([0.12, 0.12, 0.0, 0.12]),
        torch.tensor([0.005, 0.09, 0.005, 0.005]),
    )
    assert pivot[0] > 4 * pivot[1] > 0
    assert pivot[2:].sum() == 0


def test_pour_scores_the_inner_pad_under_load_and_preserves_symmetry():
    pads = torch.tensor([[[0.042, 0, 0.082], [0.031, 0, 0.086]], [[0.042, 0, 0.082], [0.031, 0, 0.053]]])
    depth, space = pour.inner_clearance(pads)
    assert depth[0] < 0.012 and depth[1] > 0.044
    assert space[0] > 5 * space[1]
    assert torch.equal(pour.inner_clearance(pads.flip(1))[1], space)
    # A partly tipped open outlet must already be worth more than a
    # blocked inversion over the receiver. The latter is a local optimum.
    score = pour.pour_alignment(torch.zeros(2), torch.deg2rad(torch.tensor([105.0, 135.0])), space)
    assert score[0] > score[1]
