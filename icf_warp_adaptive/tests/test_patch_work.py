"""Contact work must follow the live count, even across multiple worker strides."""

import fixtures
import numpy as np
import pytest
import warp as wp

from icf_warp import IcfParams
from icf_warp.patches import IcfContactPatches


@pytest.mark.parametrize("capture", [False, True])
def test_patch_work_across_strides_and_reuse(device, capture):
    cap = 143
    scene = fixtures.two_cubes(device=device, num_worlds=2, rigid_contact_max=2 * cap)
    model, state = scene.newton_model, scene.newton_state
    ground, cubes = fixtures.find_shapes(model)
    # Put all COMs at the origin with zero velocity. Each witness depth
    # encodes its source index, so the force checks catch swapped rows too.
    state.joint_q.assign(np.tile(np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32), 4))
    state.joint_qd.zero_()
    model.shape_material_mu.fill_(0.5)
    patches = IcfContactPatches(model, params=IcfParams(max_rigid_contact=cap, contact_stiffness=1024.0))
    dt = fixtures.dt_world(model, 0.005)

    origin, normal = (0, 0, 0), (0, 0, 1)
    # Invalid cross-world pair first. Its worker must still process later contacts.
    entries = [(cubes[0], cubes[3], origin, origin, normal)]
    for i in range(269):
        lower = 2 * (i % 2)
        # The cube-cube pair arrives before ground-cube, but sorts after it.
        a, b = (cubes[lower], cubes[lower + 1]) if i % 4 < 2 else (ground, cubes[lower])
        entries.append((a, b, origin, (0, 0, -(i + 1) / 65536), normal))
    contacts = fixtures.make_contacts(device, 2 * cap, entries)

    def build():
        return patches.compute(state, contacts, control=scene.newton_control, dt=dt)

    if capture:
        build()
        wp.synchronize_device(device)
        with wp.ScopedCapture(device=device) as graph:
            result = build()

    # At 129 the raw prefix crosses the grid width, while only 128
    # contacts are valid. Both branches must work in the same graph.
    for live in (2, 128, 129, len(entries), 0, 2):
        contacts.rigid_contact_count.assign(np.array([live], dtype=np.int32))
        if capture:
            wp.capture_launch(graph.graph)
        else:
            result = build()
        wp.synchronize_device(device)
        for env in range(2):
            sources = np.arange(1 + env, live, 2)
            cube_pair = (sources - 1) % 4 < 2
            groups = [g for g in (sources[~cube_pair], sources[cube_pair]) if g.size]
            counts = [len(g) for g in groups]
            assert result.env_pair_total.numpy()[env] == len(sources)
            assert result.env_active_patch_count.numpy()[env] == len(counts)
            padded = counts + [0] * (result.num_patches - len(counts))
            np.testing.assert_array_equal(result.patch_pair_count_eff.numpy()[env], padded)
            np.testing.assert_array_equal(result.patch_pair_start.numpy()[env], np.cumsum([0] + padded[:-1]))
            row = (env, slice(0, len(sources)))
            # Atomic scatter can permute contacts within a patch.
            ids = result.pair_source_contact.numpy()[row]
            slots = result.pair_patch.numpy()[row]
            np.testing.assert_array_equal(slots, np.repeat(np.arange(len(counts)), counts))
            for slot, group in enumerate(groups):
                np.testing.assert_array_equal(np.sort(ids[slots == slot]), group)
            np.testing.assert_array_equal(result.pair_fn0.numpy()[row], ids / 64.0)
            np.testing.assert_array_equal(result.pair_mu_net.numpy()[row], 0.5)
        assert bool(patches._use_full_scatter.numpy()[0]) == (live > 128)


def test_global_and_per_world_overflow(device):
    # Newton can report more contacts than it stored. Even the stored
    # contacts can overflow a single world's budget in an uneven batch.
    cap, stored = 96, 141
    scene = fixtures.free_cube(num_worlds=2, device=device, rigid_contact_max=stored)
    model = scene.newton_model
    ground, cubes = fixtures.find_shapes(model)
    entries = [(ground, cubes[i], (0, 0, 0), (0, 0, -0.02), (0, 0, 1)) for i in [0] * (stored - 1) + [1]]
    contacts = fixtures.make_contacts(device, stored, entries)
    contacts.rigid_contact_count.fill_(stored + 20)
    builder = IcfContactPatches(model, params=IcfParams(max_rigid_contact=cap))
    result = builder.compute(
        scene.newton_state, contacts, control=scene.newton_control, dt=fixtures.dt_world(model, 0.005)
    )
    assert builder._last_scatter_dim == stored
    np.testing.assert_array_equal(result.env_pair_total.numpy(), [cap, 1])
    ids = result.pair_source_contact.numpy()
    assert len(np.unique(ids[0, :cap])) == cap
    assert np.all((ids[0, :cap] >= 0) & (ids[0, :cap] < stored - 1))
    assert ids[1, 0] == stored - 1

    # The prefix now fits the short grid, but world zero still overflows.
    contacts.rigid_contact_count.fill_(cap + 1)
    builder.compute(scene.newton_state, contacts, control=scene.newton_control, dt=fixtures.dt_world(model, 0.005))
    assert builder._use_full_scatter.numpy()[0] == 1
    np.testing.assert_array_equal(result.env_pair_total.numpy(), [cap, 0])
