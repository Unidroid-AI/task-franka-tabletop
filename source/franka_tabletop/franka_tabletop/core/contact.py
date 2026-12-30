# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contact readings. A force component above ``CONTACT_FORCE_N`` counts as touching, as in the reference benchmark.

Finger sensors filter every object entity, in entity order. Each object that a task reads a pair
for has its own sensor, filtered on the bodies it is paired with.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from ..geometry import SURFACE_SLOT
from ..spec import TabletopTaskSpec
from ..success import CONTACT_FORCE_N, required_pairs

FINGER_SENSORS = ("gripper_left", "gripper_right")
SURFACE_PRIM = "table"
"""Prim name of the work surface in an env."""


def pair_sensor_name(entity: str) -> str:
    """Scene name of the sensor on object entity ``entity``."""
    return f"contact_{entity}"


def contact_partners(
    envs: Iterable[tuple[TabletopTaskSpec, Iterable[str], dict[str, str]]],
) -> dict[str, tuple[str, ...]]:
    """Per object entity, the bodies whose contact force on it any env reads.

    Args:
        envs: One ``(spec, anchor slots, slot to entity)`` per env. An anchor slot has no body, so the
            work surface stands in for it.
    """
    partners: dict[str, list[str]] = {}
    for spec, anchors, entities in envs:
        for item, partner in required_pairs(spec, frozenset(anchors)):
            body = entities.get(item)
            other = partner if partner == SURFACE_SLOT else entities.get(partner)
            if body is None or other is None:
                continue
            found = partners.setdefault(body, [])
            if other not in found:
                found.append(other)
    return {body: tuple(found) for body, found in partners.items()}


def fingers_touching(scene, num_envs: int, entities: Sequence[str]) -> dict[str, np.ndarray]:
    """Per entity, whether either finger touches it, as bool arrays of length ``num_envs``.

    ``entities`` is in finger-sensor filter order.
    """
    touching = {entity: np.zeros(num_envs, dtype=bool) for entity in entities}
    for name in FINGER_SENSORS:
        forces = _array(scene[name].data.normal_force_matrix_w)
        for index, entity in zip(_columns(scene[name], entities), entities):
            touching[entity] |= np.any(np.abs(forces[:, :, index]) > CONTACT_FORCE_N, axis=(1, 2))
    return touching


def pair_forces(scene, partners: dict[str, tuple[str, ...]]) -> dict[tuple[str, str], np.ndarray]:
    """Force [N] on each ``(entity, partner)`` body from its partner, shape ``[num_envs, 3]``.

    The whole contact force counts, which for an object at rest is what carries it. Newton's contact normals lean
    outward at the edges of a mesh, and only friction balances them: the normal forces alone add up to ten times the
    weight of a resting bowl sideways.
    """
    found: dict[tuple[str, str], np.ndarray] = {}
    for entity, others in partners.items():
        sensor = scene[pair_sensor_name(entity)]
        forces = _array(sensor.data.force_matrix_w).sum(axis=1)
        for index, other in zip(_columns(sensor, others), others):
            found[(entity, other)] = forces[:, index]
    return found


def _columns(sensor, bodies: Sequence[str]) -> list[int]:
    """Column of the force matrix that holds each of ``bodies``, which are in filter order.

    Newton sorts the columns by body index, and names them. The body of the work surface is named after its prim.
    """
    names = list(sensor.filter_object_names)
    wanted = [SURFACE_PRIM if body == SURFACE_SLOT else body for body in bodies]
    if sorted(names) != sorted(wanted):
        raise ValueError(f"contact sensor filters {names} do not match the bodies {wanted}")
    return [names.index(name) for name in wanted]


def _array(matrix) -> np.ndarray:
    """Force matrix on the host, shape ``[num_envs, bodies, filters, 3]``."""
    return matrix.torch.detach().cpu().numpy()
