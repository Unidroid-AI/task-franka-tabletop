# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Copy the modules that this task shares with another Unidroid package: robot, contacts, solver and success rules.

That package holds the originals. Name its folder in ``SHARED_CODE_DIR``, from the version that this benchmark was made
with: other versions simulate differently, and copying them would change the scores.
With the variable set, ``tests/test_shared_modules.py`` checks that the copies match.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "source" / "franka_tabletop" / "franka_tabletop"
SHARED_CODE = os.environ.get("SHARED_CODE_DIR")
"""Package to copy from. There is no default, so that a package that happens to be next to this one is not used."""
SOURCE = Path(SHARED_CODE or "").resolve()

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
    (f"{SOURCE.name}.scene.", "franka_tabletop.core."),
    (f"{SOURCE.name}.benchmark.", "franka_tabletop."),
    ("..benchmark.geometry", "..geometry"),
    ("from ..benchmark import", "from .. import"),
    (SOURCE.name, "franka_tabletop"),
    (SOURCE.name.replace("_", "-"), "franka-tabletop"),
)
"""The packages are laid out differently. Nothing else differs."""


def expected(source: str) -> str:
    """Text that the copy of the shared module ``source`` has to have."""
    text = (SOURCE / source).read_text(encoding="utf-8")
    for old, new in RENAMED:
        text = text.replace(old, new)
    return text


def expected_test(name: str) -> str:
    """Text that the copy of the shared test file ``name`` has to have."""
    return expected(f"../../../tests/{name}")


def main() -> None:
    if not SHARED_CODE:
        raise SystemExit("set SHARED_CODE_DIR to the package folder to copy from")
    # Read everything first: a checkout that lacks a module then changes nothing here.
    texts = {PACKAGE / copy: expected(source) for source, copy in SHARED.items()}
    texts |= {ROOT / "tests" / name: expected_test(name) for name in SHARED_TESTS}
    robot = "assets/robots/franka_robotiq_2f85.usd"
    robot_file = (SOURCE / robot).read_bytes()
    for path, text in texts.items():
        path.write_text(text, encoding="utf-8")
    (PACKAGE / robot).write_bytes(robot_file)
    print(f"copied {len(SHARED)} modules, {len(SHARED_TESTS)} test files and the robot file from {SHARED_CODE}")


if __name__ == "__main__":
    main()
