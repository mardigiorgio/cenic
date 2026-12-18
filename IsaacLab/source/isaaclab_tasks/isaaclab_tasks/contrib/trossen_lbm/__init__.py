# SPDX-License-Identifier: BSD-3-Clause
"""Single-arm manipulation using TRI LBM Eval objects on the Trossen rig."""

import gymnasium as gym

for task, module in (
    ("PourHang", "pour"),
    ("UtensilSort", "utensils"),
    ("FruitTransfer", "fruit"),
):
    for suffix in ("", "-Play"):
        gym.register(
            id=f"IsaacContrib-{task}-Trossen{suffix}-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.{module}:{task}EnvCfg{suffix.replace('-', '')}",
                "rsl_rl_cfg_entry_point": f"{__name__}.common:LbmRunnerCfg",
            },
        )
