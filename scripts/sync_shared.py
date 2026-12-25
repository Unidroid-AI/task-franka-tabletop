# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Copy the modules that ``task-franka-tabletop-rl`` and this task share: robot, contacts, solver and success rules.

The planner task holds the originals. Run ``python scripts/sync_shared.py`` after a change there;
``tests/test_shared_modules.py`` fails when a copy is out of date.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "source" / "franka_tabletop" / "franka_tabletop"
PLANNER = Path(os.environ.get("PLANNER_TASK_DIR") or ROOT.parent / "task-franka-tabletop-rl")
SOURCE = PLANNER / "source" / "franka_tabletop_rl" / "franka_tabletop_rl"

SHARED = {
    "scene/profile.py": "core/profile.py",
    "scene/newton.py": "core/newton.py",
    "scene/newton_solver.py": "core/newton_solver.py",
    "scene/thin_walls.py": "core/thin_walls.py",
    "scene/robot.py": "core/robot.py",
    "perception/clouds.py": "scenes/clouds.py",
    "benchmark/geometry.py": "geometry.py",
    "benchmark/predicates.py": "predicates.py",
    "benchmark/success.py": "success.py",
}
SHARED_TESTS = ("test_containment.py", "test_diagonal_lift.py", "test_thin_walls.py")
"""Tests of shared modules, so that both tasks run them."""
RENAMED = (
    ("franka_tabletop_rl.scene.", "franka_tabletop.core."),
    ("franka_tabletop_rl.benchmark.", "franka_tabletop."),
    ("..benchmark.geometry", "..geometry"),
    ("from ..benchmark import", "from .. import"),
    ("franka_tabletop_rl", "franka_tabletop"),
)
"""The packages are laid out differently. Nothing else differs."""


def expected(source: str) -> str:
    """Text that the copy of the planner module ``source`` has to have."""
    text = (SOURCE / source).read_text(encoding="utf-8")
    for old, new in RENAMED:
        text = text.replace(old, new)
    return text


def expected_test(name: str) -> str:
    """Text that the copy of the planner's test file ``name`` has to have."""
    return expected(f"../../../tests/{name}")


def main() -> None:
    for source, copy in SHARED.items():
        (PACKAGE / copy).write_text(expected(source), encoding="utf-8")
    for name in SHARED_TESTS:
        (ROOT / "tests" / name).write_text(expected_test(name), encoding="utf-8")
    robot = "assets/robots/franka_robotiq_2f85.usd"
    (PACKAGE / robot).write_bytes((SOURCE / robot).read_bytes())
    print(f"copied {len(SHARED)} modules, {len(SHARED_TESTS)} test files and the robot file from {PLANNER}")


if __name__ == "__main__":
    main()
