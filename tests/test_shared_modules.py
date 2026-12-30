# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The shared modules are exact copies, so that every task that uses them simulates and judges the same way."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import sync_shared  # noqa: E402

pytestmark = pytest.mark.skipif(not sync_shared.SHARED_CODE, reason="SHARED_CODE_DIR names no package to compare with")


@pytest.mark.parametrize("source", sorted(sync_shared.SHARED))
def test_a_shared_module_matches_its_original(source: str):
    copy = sync_shared.PACKAGE / sync_shared.SHARED[source]
    assert copy.read_text(encoding="utf-8") == sync_shared.expected(source), "run scripts/sync_shared.py"


@pytest.mark.parametrize("name", sync_shared.SHARED_TESTS)
def test_a_shared_test_matches_its_original(name: str):
    copy = sync_shared.ROOT / "tests" / name
    assert copy.read_text(encoding="utf-8") == sync_shared.expected_test(name), "run scripts/sync_shared.py"


def test_the_robot_matches_its_original():
    robot = "assets/robots/franka_robotiq_2f85.usd"
    assert (sync_shared.PACKAGE / robot).read_bytes() == (sync_shared.SOURCE / robot).read_bytes()
