# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The scored task and the planner task simulate and judge the same way, because they run the same code."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import sync_shared  # noqa: E402

pytestmark = pytest.mark.skipif(not sync_shared.PLANNER, reason="PLANNER_TASK_DIR names no checkout to compare with")


@pytest.mark.parametrize("source", sorted(sync_shared.SHARED))
def test_a_shared_module_matches_the_planner_task(source: str):
    copy = sync_shared.PACKAGE / sync_shared.SHARED[source]
    assert copy.read_text(encoding="utf-8") == sync_shared.expected(source), "run scripts/sync_shared.py"


@pytest.mark.parametrize("name", sync_shared.SHARED_TESTS)
def test_a_shared_test_matches_the_planner_task(name: str):
    copy = sync_shared.ROOT / "tests" / name
    assert copy.read_text(encoding="utf-8") == sync_shared.expected_test(name), "run scripts/sync_shared.py"


def test_both_tasks_ship_the_same_robot():
    robot = "assets/robots/franka_robotiq_2f85.usd"
    assert (sync_shared.PACKAGE / robot).read_bytes() == (sync_shared.SOURCE / robot).read_bytes()
