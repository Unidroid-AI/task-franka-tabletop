# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Newton matrix is raised a little before it is factorized, once, in worlds that still iterate."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

wp = pytest.importorskip("warp")
pytest.importorskip("mujoco_warp")


def test_the_diagonal_is_raised_once_and_only_in_worlds_that_iterate(monkeypatch):
    from franka_tabletop.core.newton_solver import lift_diagonal
    from mujoco_warp._src import solver

    seen = []
    monkeypatch.setattr(solver, "_cholesky_factorize_solve", lambda m, d, ctx, **_: seen.append(ctx.h.numpy().copy()))
    stock = solver._cholesky_factorize_solve
    with wp.ScopedDevice("cpu"):
        matrix = np.full((2, 4, 4), 2.0, dtype=np.float32)
        ctx = SimpleNamespace(h=wp.array(matrix), done=wp.array([False, True]))
        lift_diagonal(0.25)
        lift_diagonal(0.25)  # a second solver of the process does not raise it twice
        solver._cholesky_factorize_solve(SimpleNamespace(nv=3), SimpleNamespace(nworld=2), ctx)
    expected = matrix.copy()
    expected[0][np.arange(3), np.arange(3)] = 2.5  # the fourth row is padding
    np.testing.assert_array_equal(seen[0], expected)
    lift_diagonal(0.0)
    assert solver._cholesky_factorize_solve is stock
