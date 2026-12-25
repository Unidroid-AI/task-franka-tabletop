# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contacts that push a body back out of a thin wall on the side it came from. Loaded when the simulation starts.

A contact between two meshes pushes along the shortest way out. The floor of a bin is 2 mm thick and the bottom of a mug
1.3 mm, so a mug that sinks in by 0.7 mm is pushed on through. Where part of it is pushed up and part of it down, it is
stuck in the floor for good, with forces of 100,000 N that lift the bin off the table by their rounding errors.
"""

from __future__ import annotations

import newton
import warp as wp

SUDDEN_DEPTH_M = 0.0003
"""Depth [m] from which a contact cannot be new. It is less than half of the thinnest wall."""
OPPOSED = 0.5
"""Cosine between two directions from which they count as the same, and below minus which as opposite."""
_SLOTS = 1 << 20
_PROBES = 32
_DIRECTIONS = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)]


@wp.func
def _key(shape0: int, shape1: int) -> wp.uint64:
    return ((wp.uint64(shape0) << wp.uint64(32)) | wp.uint64(shape1)) + wp.uint64(1)


@wp.func
def _slot(key: wp.uint64, probe: int, slots: int) -> int:
    mixed = key * wp.uint64(0x9E3779B97F4A7C15)
    return int((mixed >> wp.uint64(40)) & wp.uint64(slots - 1)) + probe & (slots - 1)


@wp.func
def _world(points: wp.array[wp.vec3], shapes: wp.array[int], bodies: wp.array[int], pose: wp.array[wp.transform], i: int):
    body = bodies[shapes[i]]
    return points[i] if body < 0 else wp.transform_point(pose[body], points[i])


@wp.func
def _local(point: wp.vec3, shape: int, bodies: wp.array[int], pose: wp.array[wp.transform]) -> wp.vec3:
    body = bodies[shape]
    return point if body < 0 else wp.transform_point(wp.transform_inverse(pose[body]), point)


@wp.kernel(enable_backward=False)
def _turn_back(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    margin0: wp.array[float],
    margin1: wp.array[float],
    bodies: wp.array[int],
    pose: wp.array[wp.transform],
    directions: wp.array[wp.vec3],
    keys: wp.array[wp.uint64],
    seen: wp.array[int],
    depth: float,
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    turned: wp.array[int],
):
    i = wp.tid()
    if i >= count[0] or shape0[i] < 0 or shape1[i] < 0:
        return
    a = _world(point0, shape0, bodies, pose, i)
    b = _world(point1, shape1, bodies, pose, i)
    if wp.dot(normal[i], b - a) - margin0[i] - margin1[i] > -depth:
        return
    key = _key(shape0[i], shape1[i])
    before = int(0)
    for probe in range(_PROBES):
        slot = _slot(key, probe, keys.shape[0])
        if keys[slot] == key:
            before = seen[slot]
            break
        if keys[slot] == wp.uint64(0):
            break
    opposed = bool(False)
    for bit in range(directions.shape[0]):
        if before & (1 << bit):
            along = wp.dot(directions[bit], normal[i])
            if along > OPPOSED:
                return
            opposed = opposed or along < -OPPOSED
    if opposed:
        # The same two points, now as far from each other as before but overlapping in the other direction.
        normal[i] = -normal[i]
        point0[i] = _local(b, shape0[i], bodies, pose)
        point1[i] = _local(a, shape1[i], bodies, pose)
        wp.atomic_add(turned, 0, 1)


@wp.kernel(enable_backward=False)
def _remember(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    normal: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    keys: wp.array[wp.uint64],
    seen: wp.array[int],
):
    i = wp.tid()
    if i >= count[0] or shape0[i] < 0 or shape1[i] < 0:
        return
    nearest = int(0)
    for bit in range(1, directions.shape[0]):
        if wp.dot(directions[bit], normal[i]) > wp.dot(directions[nearest], normal[i]):
            nearest = bit
    key = _key(shape0[i], shape1[i])
    for probe in range(_PROBES):
        slot = _slot(key, probe, keys.shape[0])
        found = wp.atomic_cas(keys, slot, wp.uint64(0), key)
        if found == wp.uint64(0) or found == key:
            wp.atomic_or(seen, slot, 1 << nearest)
            return


class ThinWallCollisionPipeline(newton.CollisionPipeline):
    """Remembers from which directions two shapes touched at the last collision pass, and turns around contacts that are
    suddenly deep in the opposite direction.

    ``lookahead_steps`` is how many collision intervals ahead contacts are predicted."""

    def __init__(self, model, *args, lookahead_steps: float = 1.0, **kwargs):
        super().__init__(model, *args, **kwargs)
        device = model.device
        self._model = model
        self._lookahead_steps = lookahead_steps
        self._directions = wp.array([wp.normalize(wp.vec3(*d)) for d in _DIRECTIONS], dtype=wp.vec3, device=device)
        self._keys = wp.zeros(_SLOTS, dtype=wp.uint64, device=device)
        self._seen = wp.zeros(_SLOTS, dtype=wp.int32, device=device)
        self.turned = wp.zeros(1, dtype=wp.int32, device=device)
        """Contacts turned around since the start."""

    def collide(self, state, contacts, *args, dt=None, **kwargs):
        result = super().collide(state, contacts, *args, dt=None if dt is None else dt * self._lookahead_steps, **kwargs)
        c, size = contacts, contacts.rigid_contact_max
        device = self._model.device
        wp.launch(
            _turn_back,
            dim=size,
            inputs=[
                c.rigid_contact_count,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                c.rigid_contact_margin0,
                c.rigid_contact_margin1,
                self._model.shape_body,
                state.body_q,
                self._directions,
                self._keys,
                self._seen,
                SUDDEN_DEPTH_M,
            ],
            outputs=[c.rigid_contact_point0, c.rigid_contact_point1, c.rigid_contact_normal, self.turned],
            device=device,
        )
        self._keys.zero_()
        self._seen.zero_()
        wp.launch(
            _remember,
            dim=size,
            inputs=[
                c.rigid_contact_count,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                c.rigid_contact_normal,
                self._directions,
            ],
            outputs=[self._keys, self._seen],
            device=device,
        )
        return result
