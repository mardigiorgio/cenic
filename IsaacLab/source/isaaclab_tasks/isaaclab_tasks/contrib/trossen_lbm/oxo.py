# SPDX-License-Identifier: BSD-3-Clause
"""The TRI OXO plastic cutting board, shared by the rack and transfer scenes."""

from pathlib import Path

UPRIGHT_USD = str(Path(__file__).resolve().parent / "assets" / "board_upright.usda")
LENGTH, WIDTH, THICKNESS = 0.376, 0.265, 0.01275
FRICTION = 0.15
MASS_KG = 0.0697
