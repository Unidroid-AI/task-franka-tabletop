# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""``hull_contained`` skips work. These tests hold it to the plain vertex-by-plane definition."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source" / "franka_tabletop"))

from franka_tabletop.geometry import from_box, from_points, hull_contained, rotation, to_world

pytest.importorskip("scipy")
IDENTITY = (1.0, 0.0, 0.0, 0.0)


def _every_vertex_against_every_plane(item, item_pos, item_quat, container_pos, container_quat, planes) -> bool:
    local = (to_world(item_pos, item_quat, item.hull_vertices) - container_pos) @ rotation(container_quat)
    return bool(np.max(local @ planes[:, :3].T + planes[:, 3]) <= 0.0)


def _quat(rng) -> np.ndarray:
    """Unit only to float32 precision, like the simulator's."""
    quat = rng.normal(size=4)
    return (quat / np.linalg.norm(quat)).astype(np.float32)


def _ellipsoid(rng, count: int, half_axes) -> np.ndarray:
    points = rng.normal(size=(count, 3))
    # The offset puts the root away from the hull center, as in real assets.
    return points / np.linalg.norm(points, axis=1, keepdims=True) * half_axes + (0.02, -0.01, 0.05)


@pytest.mark.parametrize("half_axes", [(0.05, 0.05, 0.04), (0.09, 0.02, 0.02)], ids=["compact", "slender"])
def test_hull_contained_equals_the_plain_definition(half_axes):
    rng = np.random.default_rng(0)
    item = from_points(_ellipsoid(rng, 600, half_axes))  # more vertices than one block
    container = from_points(_ellipsoid(rng, 900, (0.14, 0.14, 0.1)))
    answers = []
    for _ in range(300):
        item_quat, container_quat, container_pos = _quat(rng), _quat(rng), rng.normal(size=3)
        center = container.hull_center + rng.normal(size=3) * 0.04
        item_pos = container_pos + rotation(container_quat) @ center - rotation(item_quat) @ item.hull_center
        args = (item, item_pos, item_quat, container_pos, container_quat, container.planes_full)
        expected = _every_vertex_against_every_plane(*args)
        assert hull_contained(*args) is expected
        answers.append(expected)
    assert 30 < sum(answers) < 270  # both answers are well covered


def test_a_vertex_on_a_face_counts_and_a_vertex_past_it_does_not():
    # Dyadic lengths [m], so the boundary is exact.
    item, container = from_box((0.125, 0.125, 0.125)), from_box((0.5, 0.5, 0.5))
    for offset, inside in ((0.1875, True), (0.1875 + 2.0**-30, False)):
        assert hull_contained(item, (offset, 0, 0), IDENTITY, (0, 0, 0), IDENTITY, container.planes_full) is inside


def test_an_item_that_no_plane_can_reach_is_inside():
    item, container = from_box((0.0625,) * 3), from_box((1.0,) * 3)
    assert hull_contained(item, (0, 0, 0), IDENTITY, (0, 0, 0), IDENTITY, container.planes_full) is True
