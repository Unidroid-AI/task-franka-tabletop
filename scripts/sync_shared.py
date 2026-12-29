# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Copy the modules that ``task-franka-tabletop-rl`` and this task share: robot, contacts, solver and success rules.

The planner task holds the originals, on the branch that this version of the benchmark was made with. Name a checkout of
that branch in ``PLANNER_TASK_DIR``: other versions simulate differently, and copying them would change the scores.
With the variable set, ``tests/test_shared_modules.py`` checks that the copies match.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "source" / "franka_tabletop" / "franka_tabletop"
PLANNER = os.environ.get("PLANNER_TASK_DIR")
"""Checkout to copy from. There is no default, so that a checkout that happens to be next to this one is not used."""
SOURCE = Path(PLANNER or "") / "source" / "franka_tabletop_rl" / "franka_tabletop_rl"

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
    if not PLANNER:
        raise SystemExit("set PLANNER_TASK_DIR to the checkout of task-franka-tabletop-rl to copy from")
    # Read everything first: a checkout that lacks a module then changes nothing here.
    texts = {PACKAGE / copy: expected(source) for source, copy in SHARED.items()}
    texts |= {ROOT / "tests" / name: expected_test(name) for name in SHARED_TESTS}
    robot = "assets/robots/franka_robotiq_2f85.usd"
    robot_file = (SOURCE / robot).read_bytes()
    for path, text in texts.items():
        path.write_text(text, encoding="utf-8")
    (PACKAGE / robot).write_bytes(robot_file)
    print(f"copied {len(SHARED)} modules, {len(SHARED_TESTS)} test files and the robot file from {PLANNER}")


if __name__ == "__main__":
    main()
