# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Procedural plate and dishrack assets (see convert_plate_rack.py)."""

import os

_USD_DIR = os.path.join(os.path.dirname(__file__), "usd")

PLATE_USD_PATH = os.path.join(_USD_DIR, "plate.usd")
DISHRACK_USD_PATH = os.path.join(_USD_DIR, "dishrack.usd")
# the raw-mesh rack as one free rigid body (RACK_RIGID=1 convert_plate_rack.py)
DISHRACK_RIGID_USD_PATH = os.path.join(_USD_DIR, "dishrack_mesh_rigid.usd")
