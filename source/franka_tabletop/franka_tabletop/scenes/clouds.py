# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Surface point clouds of benchmark assets, read from their USD files.

Points are in the spawned body's root frame [m]. The spawner replaces the translation and orientation of the
asset's default prim, and its scale when the task gives one, so the sampled geometry undoes the default prim's
own transform and then applies the effective scale. Reading needs ``pxr``. Cached clouds load with numpy alone.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from .. import geometry

SAMPLE_SPACING_M = 0.005
"""Mean distance [m] between surface samples, so thin shelves and rims stay visible to collision checks."""
MIN_POINTS = 1024
MAX_POINTS = 60000

CACHE_VERSION = 3
"""Bumped whenever sampling changes, so stale cache files are ignored."""
ENCLOSED_FLUX = 0.05
"""Mean outward flux ``x . n`` over the mean sample radius under which samples count as an open surface."""


@dataclass(frozen=True)
class ObjectCloud:
    """Root-frame geometry of one spawned asset.

    Attributes:
        points: Surface samples [m], shape ``[P, 3]``, area-weighted over the visual mesh.
        normals: Unit face normals of the samples, shape ``[P, 3]``. Orientation follows the mesh winding.
        hull_vertices: Convex hull vertices [m] of every mesh vertex, shape ``[V, 3]``. The success checks build
            their geometry from the same hull.
    """

    points: np.ndarray
    normals: np.ndarray
    hull_vertices: np.ndarray

    @property
    def low(self) -> np.ndarray:
        """Lower corner [m] of the root-frame box."""
        return self.hull_vertices.min(axis=0)

    @property
    def high(self) -> np.ndarray:
        """Upper corner [m] of the root-frame box."""
        return self.hull_vertices.max(axis=0)

    def asset_geometry(self) -> geometry.AssetGeometry:
        """Success-check geometry, identical to the tracker's mesh-based geometry. Built once."""
        return self._asset_geometry

    @cached_property
    def _asset_geometry(self) -> geometry.AssetGeometry:
        return geometry.from_points(self.hull_vertices)

    def decks(self, quat_wxyz) -> int:
        """Decks of the asset standing at ``quat_wxyz`` (:func:`~..geometry.deck_count`). Two or more is shelving."""
        up = geometry.rotation(quat_wxyz).T @ np.array([0.0, 0.0, 1.0])
        key = tuple(np.round(up, 1) + 0.0)
        if key not in self._decks:
            self._decks[key] = geometry.deck_count(self.points, self.normals, up)
        return self._decks[key]

    @cached_property
    def _decks(self) -> dict[tuple[float, ...], int]:
        return {}

    @cached_property
    def center_of_mass(self) -> np.ndarray:
        """Volume centroid [m] at uniform density, shape ``[3]``.

        The physics engine puts the center of mass there when an asset authors none. By the divergence theorem the
        centroid is ``1/4 * mean(x (x . n)) / (1/3 * mean(x . n))`` over area-weighted samples with outward normals.
        Falls back to the hull vertex mean when the samples do not enclose a volume.
        """
        offset = self.points.mean(axis=0)
        relative = self.points - offset
        flux = np.einsum("ij,ij->i", relative, self.normals)
        scale = float(np.linalg.norm(relative, axis=1).mean())
        if flux.mean() > ENCLOSED_FLUX * scale:
            center = offset + 0.75 * (relative * flux[:, None]).mean(axis=0) / flux.mean()
            if np.all((center >= self.low) & (center <= self.high)):
                return center
        return self.hull_vertices.mean(axis=0)


def cache_key(usd_path: str | Path, scale: tuple[float, ...] | None) -> str:
    """File stem of the cached cloud of ``usd_path`` at ``scale``."""
    path = Path(usd_path).resolve()
    stat = path.stat()
    text = f"{CACHE_VERSION}|{path.as_posix().lower()}|{stat.st_size}|{int(stat.st_mtime)}|{scale}"
    return f"{path.stem}_{hashlib.sha1(text.encode()).hexdigest()[:12]}"


def load_cloud(usd_path: str | Path, scale: tuple[float, ...] | None, cache_dir: Path | None) -> ObjectCloud:
    """Cloud of one asset, read from ``cache_dir`` or sampled from the USD file and cached there."""
    if cache_dir is not None:
        file = Path(cache_dir) / f"{cache_key(usd_path, scale)}.npz"
        if file.is_file():
            data = np.load(file)
            return ObjectCloud(data["points"], data["normals"], data["hull_vertices"])
    cloud = sample_usd(usd_path, scale)
    if cache_dir is not None:
        file.parent.mkdir(parents=True, exist_ok=True)
        # Several planning workers may sample the same asset at once: none may read a file that is half written.
        part = file.with_name(f"{file.stem}.{os.getpid()}.part.npz")
        np.savez_compressed(part, points=cloud.points, normals=cloud.normals, hull_vertices=cloud.hull_vertices)
        os.replace(part, file)
    return cloud


def sample_usd(usd_path: str | Path, scale: tuple[float, ...] | None, seed: int = 0) -> ObjectCloud:
    """Sample the visual surface of the default prim of ``usd_path`` about every :data:`SAMPLE_SPACING_M`.

    Raises:
        ValueError: The file has no default prim or no default-purpose geometry.
    """
    from pxr import Gf, Usd

    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    if not root or not root.IsValid():
        raise ValueError(f"{usd_path} has no default prim")
    root_world = _matrix(Gf.Matrix4d(_xform_cache().GetLocalToWorldTransform(root)))
    if scale:
        effective = np.asarray(scale, dtype=np.float64).reshape(-1)
        effective = np.broadcast_to(effective, (3,)) if effective.size == 1 else effective[:3]
    else:
        effective = np.asarray(Gf.Transform(_gf(root_world)).GetScale(), dtype=np.float64)
    to_root = np.linalg.inv(root_world)
    triangles, vertices = _collect(root, to_root)
    if len(vertices) == 0:
        raise ValueError(f"no default-purpose geometry under the default prim of {usd_path}")
    vertices = vertices * effective
    triangles = triangles * effective
    points, normals = _area_samples(triangles, vertices, seed)
    return ObjectCloud(points=points, normals=normals, hull_vertices=_hull(vertices))


def _xform_cache():
    from pxr import Usd, UsdGeom

    return UsdGeom.XformCache(Usd.TimeCode.Default())


def _matrix(gf_matrix) -> np.ndarray:
    return np.array([[gf_matrix[row][col] for col in range(4)] for row in range(4)], dtype=np.float64)


def _gf(matrix: np.ndarray):
    from pxr import Gf

    return Gf.Matrix4d(*[float(value) for value in matrix.reshape(-1)])


def _collect(root, to_root: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangles ``[T, 3, 3]`` and vertices ``[V, 3]`` of every default-purpose gprim, in the unscaled root frame."""
    from pxr import Usd, UsdGeom

    cache = _xform_cache()
    triangles: list[np.ndarray] = []
    vertices: list[np.ndarray] = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        if UsdGeom.Gprim(prim).GetPurposeAttr().Get() not in (None, UsdGeom.Tokens.default_):
            continue
        world = _matrix(cache.GetLocalToWorldTransform(prim))
        transform = world @ to_root
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            if points is None or len(points) == 0 or counts is None or indices is None:
                continue
            local = np.asarray(points, dtype=np.float64)
            faces = _fan_triangles(np.asarray(counts, dtype=np.int64), np.asarray(indices, dtype=np.int64))
        else:
            extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(prim), Usd.TimeCode.Default())
            if extent is None:
                continue
            local, faces = _box_mesh(np.asarray(extent[0], dtype=np.float64), np.asarray(extent[1], dtype=np.float64))
        moved = local @ transform[:3, :3] + transform[3, :3]
        vertices.append(moved)
        if len(faces):
            triangles.append(moved[faces])
    if not vertices:
        return np.zeros((0, 3, 3)), np.zeros((0, 3))
    return np.concatenate(triangles) if triangles else np.zeros((0, 3, 3)), np.concatenate(vertices)


def _fan_triangles(counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Vertex indices ``[T, 3]`` of a fan triangulation of polygons with ``counts`` corners."""
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rows = []
    for corners in np.unique(counts):
        if corners < 3:
            continue
        first = starts[counts == corners]
        for k in range(1, corners - 1):
            rows.append(np.stack([indices[first], indices[first + k], indices[first + k + 1]], axis=1))
    return np.concatenate(rows) if rows else np.zeros((0, 3), dtype=np.int64)


def _box_mesh(low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    faces = np.array(
        [
            [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
            [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
        ]
    )  # fmt: skip
    return corners, faces


def _area_samples(triangles: np.ndarray, vertices: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if len(triangles) == 0:
        picks = rng.choice(len(vertices), size=MIN_POINTS)
        return vertices[picks], np.tile([0.0, 0.0, 1.0], (MIN_POINTS, 1))
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    cross = np.cross(edge_a, edge_b)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    keep = area > 1e-12
    triangles, cross, area = triangles[keep], cross[keep], area[keep]
    count = int(np.clip(area.sum() / SAMPLE_SPACING_M**2, MIN_POINTS, MAX_POINTS))
    picks = rng.choice(len(triangles), size=count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1.0
    u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
    chosen = triangles[picks]
    points = chosen[:, 0] + u[:, None] * (chosen[:, 1] - chosen[:, 0]) + v[:, None] * (chosen[:, 2] - chosen[:, 0])
    normals = cross[picks] / np.linalg.norm(cross[picks], axis=1, keepdims=True)
    return points, normals


def _hull(vertices: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull, QhullError

    unique = np.unique(np.round(vertices, 7), axis=0)
    try:
        return unique[ConvexHull(unique).vertices]
    except (QhullError, ValueError):
        low, high = unique.min(axis=0), unique.max(axis=0)
        return np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
