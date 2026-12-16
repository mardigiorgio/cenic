"""Run any rigid-body Newton example under ICF or one of Newton's own solvers.

    uv run python run_newton_example.py robot_cartpole
    uv run python run_newton_example.py pyramid --solver mujoco
    uv run python run_newton_example.py robot_g1 --viewer gl
    uv run python run_newton_example.py --list

`--solver icf` (the default) runs this repo's solver; any other value runs the
named Newton solver on the identical model, which is what makes the two
directly comparable (see benchmark_newton.py for the timed version).

Mechanism: examples build their solver, with solver-specific kwargs, inside
`Example.__init__`, so the solver class must be swapped before the example is
constructed. We monkeypatch Newton's rigid-body solver classes to the requested
one. Every solver, ICF included, is then driven under the example's own CUDA
graph capture, so the comparison is like-for-like.

Unrecognized flags are forwarded to the example's parser (`--world-count`,
`--viewer`, `--device`, ...). `--num-frames` is additionally enforced here, so
it exits the GL viewer too rather than only the headless ones.

Only rigid-body / articulated examples are in scope (pendulum, cartpole, robots,
rigid contacts). Deformable / particle / cloth / MPM examples are not: ICF is a
rigid-articulation solver.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from dataclasses import replace

import newton
import newton.examples
import warp as wp

from icf_warp import IcfParams, SolverICF

# Author joint position targets in the coordinate layout, indexed like
# `joint_q`. Newton reads this flag inside `ModelBuilder.add_joint`, not at
# `finalize()`, so it has to be set before an example builds anything -- hence
# at import, above every `build_example` path. `benchmark_newton.py` and
# `scaling_benchmark.py` both come through this module, so one setting covers
# every entry point.
newton.use_coord_layout_targets = True

# Newton's built-in rigid-body solver classes that examples instantiate by
# default. Whichever solver is requested, every one of these names is pointed at
# it, so the example gets the requested solver no matter which it asked for.
_RIGID_SOLVER_NAMES = (
    "SolverMuJoCo",
    "SolverFeatherstone",
    "SolverSemiImplicit",
    "SolverXPBD",
)

# Snapshot the stock classes at import, before anything patches them. Patching
# is destructive and process-wide, so a second _patch_solvers() call would
# otherwise read back whatever the first one installed -- which silently makes
# every solver in a benchmark sweep resolve to the first one.
_ORIGINAL_SOLVERS = {
    name: getattr(newton.solvers, name, None) for name in _RIGID_SOLVER_NAMES
}

# --solver value -> Newton solver class attribute name. "icf" is this repo's.
_NEWTON_SOLVERS = {
    "mujoco": "SolverMuJoCo",
    "featherstone": "SolverFeatherstone",
    "semi_implicit": "SolverSemiImplicit",
    "xpbd": "SolverXPBD",
}

SOLVER_CHOICES = ("icf", *sorted(_NEWTON_SOLVERS))


@wp.kernel(enable_backward=False)
def _mirror_rigid_contacts_kernel(
    dst_capacity: int,
    src_count: wp.array(dtype=wp.int32),
    src_shape0: wp.array(dtype=wp.int32),
    src_shape1: wp.array(dtype=wp.int32),
    src_point0: wp.array(dtype=wp.vec3),
    src_point1: wp.array(dtype=wp.vec3),
    src_offset0: wp.array(dtype=wp.vec3),
    src_offset1: wp.array(dtype=wp.vec3),
    src_normal: wp.array(dtype=wp.vec3),
    src_force: wp.array(dtype=wp.spatial_vector),
    dst_count: wp.array(dtype=wp.int32),
    dst_shape0: wp.array(dtype=wp.int32),
    dst_shape1: wp.array(dtype=wp.int32),
    dst_point0: wp.array(dtype=wp.vec3),
    dst_point1: wp.array(dtype=wp.vec3),
    dst_offset0: wp.array(dtype=wp.vec3),
    dst_offset1: wp.array(dtype=wp.vec3),
    dst_normal: wp.array(dtype=wp.vec3),
    dst_force: wp.array(dtype=wp.spatial_vector),
):
    """Copy one contact set into another, clamped to the destination capacity.

    Everything `newton.sensors.SensorContact` reads: the count, both shape
    indices, both support points with their surface offsets, the normal, and
    the force this step's `update_contacts` just wrote. Entries past the count
    are left alone, since every reader guards on it.
    """
    tid = wp.tid()
    count = wp.min(src_count[0], dst_capacity)
    if tid == 0:
        dst_count[0] = count
    if tid >= count:
        return
    dst_shape0[tid] = src_shape0[tid]
    dst_shape1[tid] = src_shape1[tid]
    dst_point0[tid] = src_point0[tid]
    dst_point1[tid] = src_point1[tid]
    dst_offset0[tid] = src_offset0[tid]
    dst_offset1[tid] = src_offset1[tid]
    dst_normal[tid] = src_normal[tid]
    dst_force[tid] = src_force[tid]


_MIRRORED_CONTACT_FIELDS = (
    "rigid_contact_count",
    "rigid_contact_shape0",
    "rigid_contact_shape1",
    "rigid_contact_point0",
    "rigid_contact_point1",
    "rigid_contact_offset0",
    "rigid_contact_offset1",
    "rigid_contact_normal",
    "force",
)


def _mirror_contacts(src, dst) -> None:
    """Mirror `src`'s rigid contacts, forces included, into `dst`.

    Graph-capturable: one launch, no allocation and no host readback, because
    the examples that need this call `update_contacts` from inside their own
    CUDA graph capture. A field missing on either side (`force` is optional,
    and only allocated when something requested it) makes this a no-op rather
    than an error.
    """
    fields = []
    for name in _MIRRORED_CONTACT_FIELDS:
        src_array = getattr(src, name, None)
        dst_array = getattr(dst, name, None)
        if src_array is None or dst_array is None:
            return
        fields.append((src_array, dst_array))

    # The two buffers are sized independently -- the fallback pipeline takes
    # Newton's default while the example sized its own from
    # `get_max_contact_count()` -- so the copy runs over whichever is smaller
    # and the kernel clamps the count it publishes to match.
    capacity = int(min(src.rigid_contact_max, dst.rigid_contact_max))
    wp.launch(
        _mirror_rigid_contacts_kernel,
        dim=capacity,
        inputs=[capacity, *(src_array for src_array, _dst in fields)],
        outputs=[dst_array for _src, dst_array in fields],
        device=dst.rigid_contact_count.device,
    )


class _NewtonContactsMixin:
    """Runs Newton's collision pipeline for examples that never build one.

    Examples written against SolverMuJoCo's default `use_mujoco_contacts=True`
    (robot_policy, sensor_imu, selection_articulations, recording, ...) never
    construct a CollisionPipeline and pass `contacts=None` to step(), expecting
    the solver to collide for itself. Neither ICF nor a MuJoCo forced onto
    Newton contacts can: to ICF `contacts=None` means literally "no contact"
    (robot_policy's G1 free-falls through the ground plane), and MuJoCo
    dereferences it. So collide for them here. Examples that build their own
    pipeline (robot_anymal_d, robot_g1) pass a Contacts object and never reach
    it.

    The pipeline is built at construction rather than on first use: the first
    step() is usually inside the example's CUDA graph capture, where allocating
    fails with CUDA error 906 (the capture cannot depend on the legacy stream).
    Left at Newton's default capacity, which respects `model.rigid_contact_max`;
    contacts past ICF's own `max_rigid_contact` are truncated exactly as on the
    normal path.
    """

    def _init_fallback_contacts(self, model) -> None:
        self._fallback_pipeline = newton.CollisionPipeline(model)
        self._fallback_contacts = self._fallback_pipeline.contacts()
        self._stepped_on_fallback = False

    def step(self, state_in, state_out, control, contacts, dt):
        self._stepped_on_fallback = contacts is None
        if contacts is None:
            self._fallback_pipeline.collide(state_in, self._fallback_contacts)
            contacts = self._fallback_contacts
        return super().step(state_in, state_out, control, contacts, dt)

    def update_contacts(self, contacts, state=None):
        # The force writeback indexes `contacts` by the contact set the
        # preceding step() ran on, so an example that stepped on the fallback
        # set holds a *different* Contacts object and scattering into it
        # directly would be out of bounds. Fill our own set instead and mirror
        # it across, which is what SolverMuJoCo does for its internal contacts
        # (`_convert_mjw_contacts_to_newton_kernel`) and what `sensor_contact`
        # -- which collides through neither pipeline of its own -- needs to
        # report anything at all.
        if self._stepped_on_fallback and contacts is not self._fallback_contacts:
            super().update_contacts(self._fallback_contacts, state)
            _mirror_contacts(self._fallback_contacts, contacts)
            return
        super().update_contacts(contacts, state)


def _make_icf_shim(solver_kwargs: dict, orig_register):
    """A stand-in for a Newton solver class that builds a `SolverICF`.

    Swallows the example's solver-specific kwargs (they are meaningless to ICF)
    but delegates `register_custom_attributes`, because some examples
    (brick_stacking) register MuJoCo custom attributes and then read them back
    to configure the scene. Those attributes are harmless metadata to ICF.

    It also stands in a Newton collision pipeline for examples that never build
    one -- see `_NewtonContactsMixin`.
    """

    class _ShimSolver(_NewtonContactsMixin, SolverICF):
        def __init__(self, model, *args, **kwargs):
            super().__init__(model, **solver_kwargs)
            self._init_fallback_contacts(model)

        @staticmethod
        def register_custom_attributes(builder):
            for fn in orig_register:
                # Best effort: these are other solvers' attribute registrars, and
                # a solver we are not using failing to register its own optional
                # metadata must not stop the example from building.
                try:
                    fn(builder)
                except Exception:  # noqa: BLE001, S110
                    pass

    return _ShimSolver


def _make_newton_shim(solver_cls, solver: str, patched_name: str):
    """A stock Newton solver standing in for the one the example asked for.

    An example tunes the solver it was written for with kwargs meant for that
    one alone -- `SolverXPBD(model, iterations=20, enable_restitution=True)` in
    example_domino_spiral.py. Under a different `--solver` those kwargs arrive
    at a constructor that never heard of them and the example dies in
    `__init__` with a TypeError. So when the name being patched is not the
    requested solver's own, drop the kwargs entirely, exactly as
    `_make_icf_shim` does: `iterations` names a *different quantity* in each
    solver, and quietly handing XPBD's 20 to MuJoCo (whose own default is 100)
    would silently benchmark a weakened MuJoCo. When the example does construct
    the requested solver -- because `_forward_solver_choice` handed the example
    its own `--solver`, or it only ever builds that one -- the kwargs are the
    example's real configuration for it and every one is kept.

    For MuJoCo it additionally forces `use_mujoco_contacts=False`. Examples
    build SolverMuJoCo with the class default `True`, which runs MuJoCo-Warp's
    own collision pipeline; this repo compares ICF against MuJoCo's *dynamics*
    over the *same* Newton contacts, so the flag is forced off for every example
    and benchmark run.
    """
    kwargs_are_ours = patched_name == _NEWTON_SOLVERS[solver]

    class _NewtonShim(solver_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **(kwargs if kwargs_are_ours else {}))

    if solver != "mujoco":
        return _NewtonShim

    # Only MuJoCo needs the contact fallback, and only because of the flag
    # forced here: an example that hands MuJoCo `contacts=None` is one written
    # for its internal pipeline. The other Newton solvers have no such mode, so
    # every example that runs them builds a pipeline already -- giving them a
    # second one would allocate contact buffers nothing ever reads.
    class _MuJoCoShim(_NewtonContactsMixin, _NewtonShim):
        def __init__(self, model, *args, **kwargs):
            kwargs["use_mujoco_contacts"] = False
            super().__init__(model, *args, **kwargs)
            self._init_fallback_contacts(model)

    return _MuJoCoShim


def _collect_registrars():
    """The `register_custom_attributes` of the stock solvers."""
    registrars = []
    seen = set()
    for cls in _ORIGINAL_SOLVERS.values():
        fn = getattr(cls, "register_custom_attributes", None)
        if fn is not None and fn not in seen:
            seen.add(fn)
            registrars.append(fn)
    return registrars


def _patch_solvers(solver: str, solver_kwargs: dict) -> None:
    """Point every stock rigid-solver name at the requested solver class.

    Always resolves the target from `_ORIGINAL_SOLVERS`, never from the live
    module attributes, so repeated calls in one process stay correct.
    """
    if solver == "icf":
        icf_target = _make_icf_shim(solver_kwargs, _collect_registrars())
        for name in _RIGID_SOLVER_NAMES:
            if hasattr(newton.solvers, name):
                setattr(newton.solvers, name, icf_target)
        return

    solver_cls = _ORIGINAL_SOLVERS.get(_NEWTON_SOLVERS[solver])
    if solver_cls is None:
        sys.exit(
            f"Newton solver '{solver}' is unavailable in newton {newton.__version__}. "
            "For --solver mujoco make sure mujoco-warp is installed (it ships with "
            "the 'newton[sim]' extra this project depends on)."
        )
    # One shim per patched name, not one shared by all of them: the shim needs to
    # know which solver's constructor the example thought it was calling.
    for name in _RIGID_SOLVER_NAMES:
        if hasattr(newton.solvers, name):
            setattr(newton.solvers, name, _make_newton_shim(solver_cls, solver, name))


def solver_kwargs_for(max_rigid_contact: int, max_iterations: int | None = None) -> dict:
    """SolverICF kwargs for the CLI flags.

    Every tunable is a field of `IcfParams`; the CLI only exposes the two the
    flags cover and leaves the rest at their defaults.
    """
    params = replace(
        IcfParams(),
        max_rigid_contact=int(max_rigid_contact),
    )
    if max_iterations is not None:
        params = replace(params, newton_max_iterations=int(max_iterations))
    return {"params": params}


def _forward_solver_choice(parser, solver: str, example_argv: list[str]) -> list[str]:
    """Give the example back its own `--solver` when it has one and accepts ours.

    Several examples (domino_spiral, newton_cradle, balance_bird) branch on a
    `--solver` of their own, and that branch is where the solver's real
    configuration lives: MuJoCo's `njmax`/`nconmax`, XPBD's iteration count,
    Featherstone's 100 substeps, and whether the example builds a
    CollisionPipeline at all. Our parser owns `--solver` too, so it consumed the
    flag and every one of those examples silently ran its *default* branch --
    MuJoCo inheriting XPBD's tuning, with sizing left to MuJoCo-Warp's heuristic,
    which under `use_mujoco_contacts=False` sees no contacts to size for and
    under-allocates the constraint arrays. domino_spiral NaN'd out inside 200
    frames; the dominoes flew apart.

    Forwarded only when the example's parser really offers this value: `icf` is
    never one of its choices, so an ICF run keeps taking the example's default
    branch (which builds the Newton pipeline ICF needs). A MuJoCo run reaching
    the example's own branch may get `contacts=None` -- that is the case
    `_NewtonContactsMixin` covers, so Newton's pipeline still supplies every
    contact.
    """
    choices = next(
        (a.choices for a in parser._actions if a.dest == "solver" and a.choices),
        (),
    )
    if solver in choices:
        return [*example_argv, "--solver", solver]
    return example_argv


def build_example(
    name: str,
    solver: str,
    solver_kwargs: dict,
    example_argv: list[str],
):
    """Construct a Newton example wired to `solver`. Returns (example, args).

    Shared by the runner and benchmark_newton.py so both drive the examples the
    same way. The solver classes must be patched before `Example` is built.
    """
    examples = newton.examples.get_examples()
    if name not in examples:
        raise SystemExit(f"Unknown example '{name}'. Use --list to see available examples.")

    _patch_solvers(solver, solver_kwargs)

    # Import the example *fresh* every time, after patching. Examples bind the
    # solver by name at module scope (`from newton.solvers import SolverMuJoCo`,
    # example_robot_anymal_d.py:19), and that binding is made once, at first
    # import. Patching `newton.solvers.SolverMuJoCo` afterwards cannot reach it,
    # so a cached module keeps constructing whichever solver the *first*
    # _patch_solvers() call installed -- every later entry in a benchmark sweep
    # then silently re-measures the first solver. Dropping the module from
    # sys.modules re-executes its imports against the freshly patched names.
    sys.modules.pop(examples[name], None)
    module = importlib.import_module(examples[name])
    Example = module.Example

    make_parser = getattr(Example, "create_parser", newton.examples.create_parser)
    parser = make_parser()
    example_argv = _forward_solver_choice(parser, solver, example_argv)
    sys.argv = [examples[name], *example_argv]  # mirror newton.examples' argv rewrite
    viewer, args = newton.examples.init(parser)

    example = Example(viewer, args)
    return example, args


def _stop_after_num_frames(viewer, num_frames: int) -> None:
    """Make any viewer exit after `num_frames` simulated frames.

    Only the null/usd/rtx-headless viewers act on `--num-frames`; the GL viewer
    runs until its window is closed, so `--num-frames 100 --viewer gl` silently
    ran forever and had to be quit by hand. Count the frames the example
    actually steps and report not-running once the budget is spent.

    `should_step()` consumes a pending single-step request, so it is wrapped
    (called exactly once per frame by the run loop) rather than called again
    from `is_running`. Counting steps rather than rendered frames also means a
    paused viewer does not burn through the budget.
    """
    should_step, is_running = viewer.should_step, viewer.is_running
    stepped = 0

    def counted_should_step() -> bool:
        nonlocal stepped
        do_step = should_step()
        if do_step:
            stepped += 1
        return do_step

    viewer.should_step = counted_should_step
    viewer.is_running = lambda: stepped < num_frames and is_running()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,  # defer --help to the example's own parser
    )
    parser.add_argument("example", nargs="?", help="Newton example name, e.g. robot_g1.")
    parser.add_argument(
        "--solver",
        choices=SOLVER_CHOICES,
        default="icf",
        help="Solver to step the example with (default: icf).",
    )
    parser.add_argument("--max-rigid-contact", type=int, default=128, help="Per-world rigid-contact capacity.")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="ICF Newton iteration cap (solver default if unset).",
    )
    parser.add_argument("--list", action="store_true", help="List available Newton examples and exit.")
    return parser


def main() -> None:
    ours, example_argv = build_parser().parse_known_args()

    examples = newton.examples.get_examples()
    if ours.list or not ours.example:
        print("\n".join(sorted(examples)))
        return
    if ours.example not in examples:
        sys.exit(f"Unknown example '{ours.example}'. Use --list to see available examples.")

    solver_kwargs = solver_kwargs_for(ours.max_rigid_contact, ours.max_iterations)
    example, args = build_example(ours.example, ours.solver, solver_kwargs, example_argv)
    # Only honor the frame budget when it was asked for: `--num-frames` defaults
    # to 100 in Newton's parser, and cutting an interactive viewer off after 100
    # frames because nobody passed the flag would be worse than ignoring it.
    if any(a == "--num-frames" or a.startswith("--num-frames=") for a in example_argv):
        _stop_after_num_frames(example.viewer, args.num_frames)
    newton.examples.run(example, args)


if __name__ == "__main__":
    main()
