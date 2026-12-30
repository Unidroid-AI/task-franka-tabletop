# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MuJoCo Warp settings of the tabletop scene, and how its Newton model is built.

The settings start from Isaac Lab's own Franka and Robotiq 2F-85 tabletop sample,
``isaaclab_tasks/contrib/heterogeneous_tasks``. The comments give the reason wherever this scene needs another value.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg

from isaaclab.utils import configclass

from franka_tabletop.paths import cache_dir
from franka_tabletop.core.profile import DEFAULT, PhysicsProfile, Shapes

NEWTON_VERSION = "1.9"
"""Newton release that :func:`newton_models` fits. It replaces functions that Newton may change without notice."""

SOLIMP_SHAPE = (0.001, 0.5, 2.0)
"""Width [m], midpoint and power of MuJoCo's impedance curve, after its two end values."""


@configclass
class RigidFingerSolverCfg(MJWarpSolverCfg):
    """MuJoCo Warp with rigid couplings between the joints of the gripper."""

    class_type: type | str = "franka_tabletop.core.newton_solver:RigidFingerSolver"

    coupling_solref: tuple[float, float] = (DEFAULT.gripper.coupling_s, 1.0)
    coupling_solimp: tuple[float, ...] = (*DEFAULT.gripper.coupling_impedance, *SOLIMP_SHAPE)
    """Constraint response of the couplings inside the gripper."""

    diagonal_lift: float = DEFAULT.solver.diagonal_lift
    """Relative addition to the diagonal of the Newton matrix, against rounding errors."""

    braking_share: float = DEFAULT.contact.braking_share
    landing_speed: float = DEFAULT.contact.landing_speed
    robot_landing_speed: float = DEFAULT.contact.robot_landing_speed
    lookahead_steps: float = DEFAULT.contact.lookahead_steps
    """How a body is slowed down that is about to hit another one."""

    use_speculative_contacts: bool = True
    """Slow down surfaces that would meet within the step. Needs ``speculative_contact_gap_max`` of the collision cfg."""


def newton_mjwarp_cfg(profile: PhysicsProfile = DEFAULT) -> NewtonCfg:
    """Solver and contact settings of a full tabletop stage."""
    solver, gripper = profile.solver, profile.gripper
    return NewtonCfg(
        solver_cfg=RigidFingerSolverCfg(
            solver="newton",
            integrator="implicitfast",
            # Per env. The sample's 2048 and 512 overflow on this clutter, which drops contacts.
            njmax=profile.capacity.constraints,
            nconmax=profile.capacity.contacts,
            impratio=solver.impratio,
            # With the sample's pyramidal cone a held object creeps out of the grip within about 2 s.
            cone="elliptic",
            iterations=solver.iterations,
            ls_iterations=solver.ls_iterations,
            diagonal_lift=solver.diagonal_lift,
            braking_share=profile.contact.braking_share,
            landing_speed=profile.contact.landing_speed,
            robot_landing_speed=profile.contact.robot_landing_speed,
            lookahead_steps=profile.contact.lookahead_steps,
            use_mujoco_contacts=False,
            ccd_iterations=35,
            coupling_solref=(gripper.coupling_s, 1.0),
            coupling_solimp=(*gripper.coupling_impedance, *SOLIMP_SHAPE),
        ),
        collision_cfg=NewtonCollisionPipelineCfg(
            broad_phase="sap",
            rigid_contact_max=1048576,
            # Of the whole scene. Exact repeats (``deterministic``) allow no more. 120 cluttered envs used 77,000.
            max_triangle_pairs=1048575,
            speculative_contact_gap_max=profile.contact.lookahead_m,
            # Unused objects are all parked at one point, and fixed objects stand on the fixed table.
            include_static_kinematic_pairs=False,
        ),
        num_substeps=solver.substeps,
        collision_decimation=solver.collide_every,
        bvh_constructor_geometry="sah",
    )


@contextmanager
def newton_models(profile: PhysicsProfile = DEFAULT) -> Iterator[None]:
    """Adapt how Isaac Lab builds the Newton model of this scene, while the env is created.

    Convex pieces and signed distance fields are kept in :func:`~franka_tabletop.paths.cache_dir` between runs.

    Raises:
        RuntimeError: The installed Newton is another release than :data:`NEWTON_VERSION`.
    """
    import newton

    if not newton.__version__.startswith(f"{NEWTON_VERSION}."):
        raise RuntimeError(f"the scene is built for Newton {NEWTON_VERSION}, but {newton.__version__} is installed")
    from isaaclab_newton.cloner import replicate
    from newton._src.geometry import utils as newton_geometry
    from newton._src.sim import builder as newton_builder
    from newton.selection import ArticulationView

    import coacd  # noqa: F401  # crashes when it is first loaded after the model build has started

    build, split = replicate.build_source_builders, newton_builder.split_mesh_components
    fit_box = newton_geometry.compute_inertia_obb
    construct, mesh_cache = ArticulationView.__init__, newton.config.cache_dir_meshes
    cook_sdf, sdf_cache = newton.Mesh.build_sdf, cache_dir() / "newton_sdfs"
    sdf_cache.mkdir(parents=True, exist_ok=True)

    def build_source_builders(*args, **kwargs):
        builders = build(*args, **kwargs)
        for builder in builders.values():
            _cap_friction(builder, profile.contact.max_friction)
            if any("Robotiq" in label for label in builder.body_label):
                _gripper_fields(builder, profile.shapes)
                builder.shape_material_mu_torsional = [profile.contact.torsion_m] * builder.shape_count
            else:
                _mesh_primitives(builder, profile.shapes)
                builder.shape_material_mu_rolling = [profile.contact.rolling_m] * builder.shape_count
        return builders

    def whole_mesh(mesh):
        """All pieces as one mesh, so that an asset's hull limit counts for the object and not per piece."""
        pieces = split(mesh)
        offsets = np.cumsum([0] + [len(vertices) for vertices, _ in pieces[:-1]])
        faces = [face + offset for (_, face), offset in zip(pieces, offsets)]
        return [(np.concatenate([vertices for vertices, _ in pieces]), np.concatenate(faces))]

    def tight_box(vertices, *args, **kwargs):
        return _smaller_box(vertices, *fit_box(vertices, *args, **kwargs))

    def cached_sdf(self, *args, **kwargs):
        kwargs.setdefault("cache_dir", sdf_cache)
        if profile.shapes.edge_merge_m > 0.0:
            kwargs.update(edge_box_absorption=True, edge_box_half_normal=profile.shapes.edge_merge_m)
            kwargs.update(edge_box_half_lateral=10.0 * profile.shapes.edge_merge_m)
        return cook_sdf(self, *args, **kwargs)

    def init(self, *args, **kwargs):
        # Envs hold different objects, so their shape counts differ. Joints and links still share one layout.
        kwargs["homogeneous"] = False
        construct(self, *args, **kwargs)

    replicate.build_source_builders = build_source_builders
    newton_builder.split_mesh_components = whole_mesh
    newton_geometry.compute_inertia_obb = newton_builder.compute_inertia_obb = tight_box
    ArticulationView.__init__ = init
    newton.Mesh.build_sdf = cached_sdf
    newton.config.cache_dir_meshes = str(cache_dir() / "newton_meshes")
    try:
        yield
    finally:
        replicate.build_source_builders = build
        newton_builder.split_mesh_components = split
        newton_geometry.compute_inertia_obb = newton_builder.compute_inertia_obb = fit_box
        ArticulationView.__init__ = construct
        newton.Mesh.build_sdf = cook_sdf
        newton.config.cache_dir_meshes = mesh_cache


def _smaller_box(vertices, transform, half_extents):
    """The box of Newton's fit, or the axis-aligned one when that is no larger.

    Newton turns its box to the inertia axes of the mesh. A cube has none, so its box comes out turned at random and
    about 10% too long on each side.
    """
    import warp as wp

    vertices = np.asarray(vertices, dtype=np.float64)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    aligned = (high - low) / 2.0
    if np.prod(aligned) > np.prod(np.asarray(half_extents, dtype=np.float64)) * 1.001:
        return transform, half_extents
    return wp.transform(wp.vec3(*((low + high) / 2.0).tolist()), wp.quat_identity()), wp.vec3(*aligned.tolist())


def _cap_friction(builder, largest: float) -> None:
    """Lower the sliding friction of every shape to at most ``largest``."""
    builder.shape_material_mu = [min(mu, largest) for mu in builder.shape_material_mu]
    builder.shape_material_mu_static = [
        None if mu is None else min(mu, largest) for mu in builder.shape_material_mu_static
    ]


def _set_sdf(builder, shape: int, extent_m: float, shapes: Shapes) -> None:
    """Collide ``shape`` as a mesh with a signed distance field. An asset with thin walls asks for finer cells itself."""
    from newton import GeoType

    builder.shape_type[shape] = GeoType.MESH
    asked = builder.shape_sdf_target_voxel_size[shape] or shapes.voxel_m
    builder.shape_sdf_target_voxel_size[shape] = max(min(asked, shapes.voxel_m), extent_m / shapes.max_cells)
    builder.shape_sdf_narrow_band_range[shape] = (-shapes.band_m, shapes.band_m)


def _mesh_primitives(builder, shapes: Shapes) -> None:
    """Turn the boxes and cylinders of objects and tables into meshes of the same size.

    MuJoCo Warp puts different shapes at the same place of two envs only when both are meshes. An SDF is needed,
    because a large convex slab gives sideways contact normals that launch the objects standing on it.

    An object that collides as its display mesh, as the rack does, gets an SDF too. Its mesh has open seams, at which
    Newton otherwise takes free space for the inside of the object: a hand between two boards is thrown out.
    """
    from newton import Axis, GeoType, Mesh

    for shape, kind in enumerate(builder.shape_type):
        if builder.shape_body[shape] >= 0 and kind == GeoType.MESH:
            size = np.ptp(np.asarray(builder.shape_source[shape].vertices), axis=0) * np.asarray(builder.shape_scale[shape])
            _set_sdf(builder, shape, float(np.abs(size).max()), shapes)
            continue
        if builder.shape_body[shape] < 0 or kind not in (GeoType.BOX, GeoType.CYLINDER):
            continue
        x, y, z = (float(value) for value in builder.shape_scale[shape])
        if kind == GeoType.BOX:
            mesh = Mesh.create_box(x, y, z, duplicate_vertices=False, compute_inertia=False)
        else:  # radius, half height
            mesh = Mesh.create_cylinder(x, y, up_axis=Axis.Z, segments=48, compute_inertia=False)
        builder.shape_source[shape] = mesh
        builder.shape_scale[shape] = (1.0, 1.0, 1.0)
        _set_sdf(builder, shape, 2.0 * max(x, y, z), shapes)


def _gripper_fields(builder, shapes: Shapes) -> None:
    """Give every colliding mesh of the gripper a distance field.

    Raises:
        RuntimeError: The pads are cut into convex pieces. Their edges wedge into a held object, which then stays on
            the open hand.
    """
    from newton import GeoType, ShapeFlags

    uncut = set()
    for shape, kind in enumerate(builder.shape_type):
        body = builder.shape_body[shape]
        if body < 0 or "Robotiq" not in builder.body_label[body] or kind not in (GeoType.CONVEX_MESH, GeoType.MESH):
            continue
        if not builder.shape_flags[shape] & ShapeFlags.COLLIDE_SHAPES:
            continue
        if kind == GeoType.MESH:
            uncut.add(builder.body_label[body].rsplit("/", 1)[-1])
        _set_sdf(builder, shape, 0.0, shapes)
    if not {"left_inner_finger", "right_inner_finger"} <= uncut:
        raise RuntimeError("the robot file has no uncut finger pads, see scripts/build_robot.py")
