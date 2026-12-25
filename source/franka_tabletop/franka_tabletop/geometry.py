# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Object geometry for the success checks, built the way the reference benchmark builds it. Lengths are [m].

Each asset keeps, in its root frame, the box around its mesh, the center of that box, the vertex
mean of its convex hull, and the hull face planes ``n . x + d <= 0``. The open-top planes drop the
faces that look up, so a container reaches up without bound. Samples spread evenly through the hull measure how
much of an object lies inside a container (:func:`inside_fraction`), and :func:`deck_count` tells shelving, which
carries objects on its decks, from a container with one floor and a rim.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

# Hull faces with an outward normal z of at least this much form the rim cap of an open-top container.
OPEN_TOP_THRESHOLD = 0.7

_HULL_MARGIN = 1e-9
"""Slack [m] of the box bound in :func:`hull_contained`, far above float rounding of the planes."""

_CENTER_MARGIN = 1e-9
"""Slack [m] of the center test in :func:`hull_contained`, for float rounding."""

_HULL_CHUNK = 256
"""Planes tested per vertex product in :func:`hull_contained`."""

VOLUME_SAMPLES = 256
"""Samples spread through an asset's convex hull, for :func:`inside_fraction`."""

DECK_CELL_M = 0.03
"""Cell size [m] of the grid on which :func:`deck_count` measures how much of the footprint a level covers."""
DECK_CORE = 0.6
"""Central share of the footprint, per axis, that a deck has to cover; a rim only runs around it."""
DECK_COVER = 0.5
"""Share of the core cells that a level has to cover to count as a deck."""
DECK_GAP_M = 0.06
"""Height difference [m] under which two levels are the same deck, such as the two faces of a thick floor."""

SURFACE_SLOT = "surface"
"""Reserved slot of the work surface. A task slot of this name is not allowed."""

_CORNER_SIGNS = np.array([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])


@dataclass(frozen=True)
class AssetGeometry:
    """Root-frame geometry of one asset.

    Attributes:
        box_corners: Box corners [m], shape ``[8, 3]``.
        box_center: Center of the box [m], shape ``[3]``.
        hull_center: Mean of the convex hull vertices [m], shape ``[3]``. A containment test uses it.
        hull_vertices: Convex hull vertices [m], shape ``[V, 3]``. ``inside`` requires every one of them
            to lie in the container.
        planes_full: Closed hull planes ``(nx, ny, nz, d)``, shape ``[F, 4]``.
        planes_open_top: Planes of the hull without the upward faces, shape ``[F_kept, 4]``.
        volume_samples: Points spread evenly through the convex hull [m], shape ``[S, 3]``, which
            :func:`inside_fraction` counts. ``None`` falls back to the hull vertices.
    """

    box_corners: np.ndarray
    box_center: np.ndarray
    hull_center: np.ndarray
    hull_vertices: np.ndarray
    planes_full: np.ndarray
    planes_open_top: np.ndarray
    volume_samples: np.ndarray | None = None


def open_top_planes(planes: np.ndarray, axis: int = 2, threshold: float = OPEN_TOP_THRESHOLD) -> np.ndarray:
    """Planes whose outward normal has an ``axis`` component below ``threshold``."""
    return planes[planes[:, axis] < threshold]


def from_points(points: np.ndarray) -> AssetGeometry:
    """Geometry of mesh points [m] in the root frame.

    Raises:
        scipy.spatial.QhullError: The points do not span a volume.
    """
    from scipy.spatial import ConvexHull

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    hull = ConvexHull(points)
    planes = np.asarray(hull.equations, dtype=np.float64)
    return AssetGeometry(
        box_corners=_box_corners(low, high),
        box_center=(low + high) / 2.0,
        hull_center=points[hull.vertices].mean(axis=0),
        hull_vertices=points[hull.vertices],
        planes_full=planes,
        planes_open_top=open_top_planes(planes),
        volume_samples=_volume_samples(low, high, planes),
    )


def _volume_samples(low: np.ndarray, high: np.ndarray, planes: np.ndarray, count: int = VOLUME_SAMPLES) -> np.ndarray:
    """``count`` points spread evenly through the polytope ``planes`` inside the box ``low`` to ``high``, ``[count, 3]``.

    A fixed low-discrepancy sequence, so the same asset always gets the same samples.
    """
    # Kronecker sequence on the plastic number: even in the box from its first points on.
    root = 1.2207440846057596
    steps = np.array([1.0 / root, 1.0 / root**2, 1.0 / root**3])
    kept: list[np.ndarray] = []
    found, start = 0, 1
    for _ in range(64):
        unit = np.mod(0.5 + np.arange(start, start + 4 * count)[:, None] * steps, 1.0)
        start += 4 * count
        points = low + unit * (high - low)
        inside = np.max(points @ planes[:, :3].T + planes[:, 3], axis=1) <= 0.0
        kept.append(points[inside])
        found += int(inside.sum())
        if found >= count:
            break
    samples = np.concatenate(kept)[:count]
    return samples if len(samples) else ((low + high) / 2.0).reshape(1, 3)


def from_box(size_m, warn: str | None = None) -> AssetGeometry:
    """Geometry of the ``size_m`` box centered on the root. ``warn`` names the asset that lacks a mesh."""
    if warn is not None:
        warnings.warn(f"{warn} has no mesh; success uses its size_m box", stacklevel=2)
    half = np.asarray(size_m, dtype=np.float64).reshape(3) / 2.0
    eye = np.eye(3)
    corners = _box_corners(-half, half)
    planes = np.concatenate(
        [np.concatenate([eye, -half[:, None]], axis=1), np.concatenate([-eye, -half[:, None]], axis=1)]
    )
    return AssetGeometry(
        box_corners=corners,
        box_center=np.zeros(3),
        hull_center=np.zeros(3),
        hull_vertices=corners,
        planes_full=planes,
        planes_open_top=open_top_planes(planes),
        volume_samples=_volume_samples(-half, half, planes),
    )


def _box_corners(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return (low + high) / 2.0 + _CORNER_SIGNS * (high - low) / 2.0


def read_local_points(stage, prim_path: str) -> np.ndarray:
    """Mesh points [m] of a prim in its own rotated frame, at world scale.

    Default-purpose geometry only, including instance proxies. A mesh gives its points. An implicit
    shape (cube, cylinder, sphere, ...) gives the corners of its extent, so a work surface built from
    cubes keeps its real top. Undoing the prim's rotation and translation but not its scale keeps
    meters, whatever units the asset was authored in.

    Raises:
        ValueError: No prim or no geometry at ``prim_path``.
    """
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"no prim at {prim_path}")
    time = Usd.TimeCode.Default()
    cache = UsdGeom.XformCache(time)
    to_local = np.array(cache.GetLocalToWorldTransform(prim).RemoveScaleShear().GetInverse())
    chunks = []
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not child.IsA(UsdGeom.Gprim):
            continue
        if UsdGeom.Gprim(child).GetPurposeAttr().Get() not in (None, UsdGeom.Tokens.default_):
            continue
        if child.IsA(UsdGeom.Mesh):
            points = UsdGeom.Mesh(child).GetPointsAttr().Get()
        else:
            extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(child), time)
            points = None if extent is None else _box_corners(*np.asarray(extent))
        if points is None or len(points) == 0:
            continue
        to_world = np.array(cache.GetLocalToWorldTransform(child))
        chunks.append(_transformed(np.asarray(points, dtype=np.float64), to_world @ to_local))
    if not chunks:
        raise ValueError(f"no geometry under {prim_path}")
    return np.concatenate(chunks)


def _transformed(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """``points [N, 3]`` through an affine USD matrix ``[4, 4]``, which multiplies row vectors from the right."""
    return points @ matrix[:3, :3] + matrix[3, :3]


def rotation(quat_wxyz) -> np.ndarray:
    """Body-to-world rotation matrix of a wxyz quaternion."""
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)[:4]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def to_world(pos, quat_wxyz, local: np.ndarray) -> np.ndarray:
    """Root-frame points [m] in the env frame. ``local`` has shape ``[..., 3]``."""
    origin = np.asarray(pos, dtype=np.float64).reshape(3)
    return np.asarray(local, dtype=np.float64) @ rotation(quat_wxyz).T + origin


def world_box_corners(geometry: AssetGeometry, pos, quat_wxyz) -> np.ndarray:
    """Box corners [m] in the env frame, shape ``[8, 3]``."""
    return to_world(pos, quat_wxyz, geometry.box_corners)


def world_box_center(geometry: AssetGeometry, pos, quat_wxyz) -> np.ndarray:
    """Box center [m] in the env frame."""
    return to_world(pos, quat_wxyz, geometry.box_center)


def hull_center_in(
    item: AssetGeometry, item_pos, item_quat, container_pos, container_quat, planes: np.ndarray, margin: float = 0.0
) -> bool:
    """Whether the item's hull center is inside the polytope ``planes`` of the container, give or take ``margin`` [m]."""
    point = to_world(item_pos, item_quat, item.hull_center)
    local = rotation(container_quat).T @ (point - np.asarray(container_pos, dtype=np.float64).reshape(3))
    return bool(np.max(planes[:, :3] @ local + planes[:, 3]) <= margin)


def hull_contained(item: AssetGeometry, item_pos, item_quat, container_pos, container_quat, planes: np.ndarray) -> bool:
    """Whether every convex-hull vertex of ``item`` is inside the polytope ``planes``.

    The container polytope is convex, so this is the whole object. A vertex on a face counts.
    """
    if len(item.hull_vertices) == 0 or len(planes) == 0:
        return False
    origin = np.asarray(container_pos, dtype=np.float64).reshape(3)
    # The center is a mix of the vertices, so a plane it violates is violated by a vertex as well. This one
    # point settles most calls: a body that stands somewhere else.
    if not hull_center_in(item, item_pos, item_quat, container_pos, container_quat, planes, _CENTER_MARGIN):
        return False
    local = (to_world(item_pos, item_quat, item.hull_vertices) - origin) @ rotation(container_quat)
    # The hull lies inside the item's box, so the box corners bound each plane's largest value. A plane
    # whose bound is clearly negative cannot be violated. The rest are tried worst bound first, in
    # chunks, so a part that sticks out stops after the first chunk. The result is exact.
    corners = (to_world(item_pos, item_quat, item.box_corners) - origin) @ rotation(container_quat)
    bound = (corners @ planes[:, :3].T).max(axis=0) + planes[:, 3]
    live = np.flatnonzero(bound > -_HULL_MARGIN)
    if len(live) == 0:
        return True
    live = live[np.argsort(-bound[live])]
    for start in range(0, len(live), _HULL_CHUNK):
        chunk = planes[live[start : start + _HULL_CHUNK]]
        if np.max(local @ chunk[:, :3].T + chunk[:, 3]) > 0.0:
            return False
    return True


def inside_fraction(
    item: AssetGeometry, item_pos, item_quat, container_pos, container_quat, planes: np.ndarray
) -> float:
    """Share of the item's convex hull volume that lies inside the polytope ``planes`` of the container, in [0, 1].

    Counted on the item's :attr:`~AssetGeometry.volume_samples`. With the closed hull of an open container this is
    the part of the object below the rim and within the walls: about zero for an object that rests on the rim or on
    a heap above it, however well its center sits over the opening.
    """
    samples = item.volume_samples if item.volume_samples is not None else item.hull_vertices
    if len(samples) == 0 or len(planes) == 0:
        return 0.0
    world = to_world(item_pos, item_quat, samples)
    local = (world - np.asarray(container_pos, dtype=np.float64).reshape(3)) @ rotation(container_quat)
    worst = np.full(len(local), -np.inf)
    for start in range(0, len(planes), _HULL_CHUNK):
        chunk = planes[start : start + _HULL_CHUNK]
        worst = np.maximum(worst, np.max(local @ chunk[:, :3].T + chunk[:, 3], axis=1))
    return float(np.mean(worst <= 0.0))


def deck_count(points: np.ndarray, normals: np.ndarray, up: np.ndarray) -> int:
    """Number of decks of a body: level surfaces, at separate heights, that each span the middle of its footprint.

    A bin, bowl or mug has one, its floor; its rim runs around the middle of the footprint without covering it.
    Shelving has one per board. ``points`` ``[N, 3]`` are surface samples about 5 mm apart and ``normals`` their unit
    normals, both in the body's root frame, and ``up`` is the world's up direction in that frame.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    up = np.asarray(up, dtype=np.float64).reshape(3)
    up = up / max(float(np.linalg.norm(up)), 1e-12)
    if len(points) < 3:
        return 0
    seed = np.eye(3)[int(np.argmin(np.abs(up)))]
    first = np.cross(up, seed)
    first /= np.linalg.norm(first)
    second = np.cross(up, first)
    plane = points @ np.stack([first, second], axis=1)
    low, high = plane.min(axis=0), plane.max(axis=0)
    margin = (1.0 - DECK_CORE) / 2.0 * (high - low)
    core_low, core_high = low + margin, high - margin
    shape = np.maximum(np.ceil((core_high - core_low) / DECK_CELL_M).astype(int), 1)
    # Mesh winding decides which way a normal points, so a level face may look up or down.
    level = np.abs(normals @ up) > 0.9
    in_core = np.all((plane >= core_low) & (plane <= core_high), axis=1)
    keep = level & in_core
    if not keep.any():
        return 0
    heights = points[keep] @ up
    cells = np.minimum(((plane[keep] - core_low) / DECK_CELL_M).astype(int), shape - 1)
    flat = cells[:, 0] * shape[1] + cells[:, 1]
    order = np.argsort(heights)
    heights, flat = heights[order], flat[order]
    decks: list[float] = []
    start = 0
    for stop in [*(np.flatnonzero(np.diff(heights) > 0.02) + 1), len(heights)]:
        covered = len(np.unique(flat[start:stop])) / float(shape[0] * shape[1])
        if covered >= DECK_COVER:
            height = float(heights[start:stop].mean())
            if not decks or height - decks[-1] > DECK_GAP_M:
                decks.append(height)
            else:
                decks[-1] = height
        start = stop
    return len(decks)


def box_extents(geometry: AssetGeometry) -> np.ndarray:
    """Edge lengths [m] of the root-frame box, shape ``[3]``."""
    corners = geometry.box_corners
    return corners.max(axis=0) - corners.min(axis=0)


def centerline_inside_length(
    item: AssetGeometry,
    item_pos,
    item_quat,
    container_pos,
    container_quat,
    planes: np.ndarray,
    step_m: float = 0.01,
) -> float:
    """Longest contiguous centerline run [m] of ``item`` inside the polytope ``planes``.

    The centerline is the root-frame box center, sampled along the longest box edge about every
    ``step_m``. A single sample inside has length 0.
    """
    extents = box_extents(item)
    axis = int(np.argmax(extents))
    length = float(extents[axis])
    if length <= 1e-9 or len(planes) == 0 or step_m <= 0.0:
        return 0.0
    count = max(2, int(np.ceil(length / step_m)) + 1)
    local = np.repeat(item.box_center.reshape(1, 3), count, axis=0)
    local[:, axis] = item.box_center[axis] + np.linspace(-0.5 * length, 0.5 * length, count)
    world = to_world(item_pos, item_quat, local)
    origin = np.asarray(container_pos, dtype=np.float64).reshape(3)
    container_local = (world - origin) @ rotation(container_quat)
    # Samples lie on one segment, so a plane's largest value is at an end; planes clearly negative at both ends
    # cannot exclude any sample.
    bound = (container_local[[0, -1]] @ planes[:, :3].T).max(axis=0) + planes[:, 3]
    live = planes[bound > -_HULL_MARGIN]
    inside = np.max(container_local @ live[:, :3].T + live[:, 3], axis=1) <= 0.0 if len(live) else np.ones(count, dtype=bool)
    best = current = 0
    for flag in inside:
        current = current + 1 if flag else 0
        best = max(best, current)
    if best <= 1:
        return 0.0
    return (best - 1) * length / (count - 1)
