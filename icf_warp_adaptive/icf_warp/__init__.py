"""ICF (Irrotational Contact Fields), a Newton solver backend in Warp.

`SolverICF` is a `newton.solvers.SolverBase`: it takes a `newton.Model` and
steps `newton.State`/`newton.Control`/`newton.Contacts` in place, so it drops
into any rigid-body Newton example in place of SolverMuJoCo/SolverXPBD. Every
solver default lives on `IcfParams`.

    from icf_warp import SolverICF, IcfParams
    solver = SolverICF(model, params=IcfParams(newton_tolerance=1e-6))

"""

from icf_warp.adaptive_params import IcfAdaptiveParams
from icf_warp.params import IcfParams
from icf_warp.solver import SolverICF
from icf_warp.solver_adaptive import SolverICFAdaptive

__all__ = ["IcfAdaptiveParams", "IcfParams", "SolverICF", "SolverICFAdaptive"]
