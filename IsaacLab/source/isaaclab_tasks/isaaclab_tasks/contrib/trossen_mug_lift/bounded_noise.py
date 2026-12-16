# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Action noise that stays learnable at the bounds of its range."""

from __future__ import annotations

import os

import torch
from rsl_rl.modules.distribution import GaussianDistribution
from torch.distributions import Normal


class BoundedGaussianDistribution(GaussianDistribution):
    """The stock Gaussian with its std parameter kept inside ``std_range``.

    The stock module clamps the parameter's value on the way out and leaves the parameter itself free. Past a bound
    the clamp passes no gradient, so a parameter that one optimizer step carries over a bound never comes back: a std
    that starts at its ceiling and is first pushed up stays at the ceiling for the rest of training. Here the value is
    clamped and the gradient passes through to the parameter, so a parameter past a bound still follows a gradient
    that points back inside; and the parameter is put back onto the bound whenever the distribution is built without
    gradients, so it cannot run away past a bound while the gradient points outward.

    The projection writes the parameter in place, which is only safe when no graph that read it awaits its backward
    pass. The rollout builds the distribution without gradients, between optimizer updates; the update builds it with
    gradients and can reuse the distribution for the gradient penalty.

    ``S2R_MEAN_ACTION_ENVS=<n>``: in the rollout the first ``n`` rows act on the mean. The env a development clip
    records is row 0, so the clip shows what the policy does without exploration noise, which is what is deployed."""

    # PPO can reuse the mean during a gradient-enabled update. The scale
    # is shared by all rows and mean_rows only affects rollout sampling.
    _cenic_stateless_gaussian = True

    mean_rows = int(os.environ.get("S2R_MEAN_ACTION_ENVS", "0"))

    def update(self, mlp_output: torch.Tensor) -> None:
        scalar = self.std_type == "scalar"
        param = self.std_param if scalar else self.log_std_param
        low, high = self.std_range if scalar else self.log_std_range
        if not torch.is_grad_enabled():
            param.data.clamp_(low, high)
        bounded = param + (param.clamp(low, high) - param).detach()
        self._distribution = Normal(mlp_output, bounded if scalar else torch.exp(bounded))

    def sample(self) -> torch.Tensor:
        out = super().sample()
        # Only rollouts with gradients disabled use deterministic rows.
        if self.mean_rows and not torch.is_grad_enabled() and out.shape[0] > self.mean_rows:
            out[: self.mean_rows] = self._distribution.mean[: self.mean_rows]
        return out
