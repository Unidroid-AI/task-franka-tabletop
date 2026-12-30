# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MuJoCo Warp solver with rigid couplings inside the gripper. Loaded when the simulation starts."""

from __future__ import annotations

import numpy as np
import warp as wp
from isaaclab_newton.physics.mjwarp_solver import MJWarpSolver

from .thin_walls import ThinWallCollisionPipeline

MUJOCO_WARP_VERSION = "4.1"
"""Release that :func:`lift_diagonal` fits. It wraps a function that MuJoCo Warp may change without notice."""

COUPLED_JOINTS = (
    "right_outer_knuckle_joint",
    "left_inner_finger_joint",
    "right_inner_finger_joint",
    "left_inner_finger_knuckle_joint",
    "right_inner_finger_knuckle_joint",
)


@wp.kernel
def _raise_diagonal(matrix: wp.array3d[wp.float32], done: wp.array[wp.bool], factor: float):
    world, dof = wp.tid()
    if not done[world]:
        matrix[world, dof, dof] *= factor


def lift_diagonal(share: float) -> None:
    """Make every MuJoCo Warp solver of this process raise the diagonal of its matrix by ``share`` before factorizing.

    Two free bodies pressed hard against each other are almost one body to the contacts. The smallest eigenvalue of the
    scaled matrix is then about 1e-7, the precision of its entries, and the factorization returns NaN by chance. The
    matrix only gives the search direction, and the solver stops at the same forces.

    Raises:
        RuntimeError: The installed MuJoCo Warp is another release than :data:`MUJOCO_WARP_VERSION`.
    """
    import mujoco_warp
    from mujoco_warp._src import solver

    if not mujoco_warp.__version__.startswith(f"{MUJOCO_WARP_VERSION}."):
        raise RuntimeError(f"the solver is built for MuJoCo Warp {MUJOCO_WARP_VERSION}, not {mujoco_warp.__version__}")
    factorize = getattr(solver._cholesky_factorize_solve, "original", solver._cholesky_factorize_solve)

    def lifted(m, d, ctx, *args, **kwargs):
        wp.launch(_raise_diagonal, dim=(d.nworld, min(m.nv, ctx.h.shape[1])), inputs=[ctx.h, ctx.done, 1.0 + share])
        factorize(m, d, ctx, *args, **kwargs)

    lifted.original = factorize
    solver._cholesky_factorize_solve = lifted if share > 0.0 else factorize


@wp.kernel(enable_backward=False)
def _brake(
    count: wp.array[int],
    timestep: wp.array[float],
    world: wp.array[int],
    clearance: wp.array[float],
    address: wp.array2d[int],
    geoms: wp.array[wp.vec2i],
    geom_landing: wp.array[float],
    share: float,
    velocity: wp.array2d[float],
    acceleration: wp.array2d[float],
):
    i = wp.tid()
    if i >= count[0] or clearance[i] <= 0.0 or address[i, 0] < 0:
        return
    w, row = world[i], address[i, 0]
    h = timestep[w % timestep.shape[0]]
    landing = wp.max(geom_landing[geoms[i][0]], geom_landing[geoms[i][1]])
    acceleration[w, row] = -(velocity[w, row] + share * clearance[i] / h + landing) / h


class _BrakingStep:
    """MuJoCo Warp's functions, with :func:`_brake` before the second half of a step."""

    def __init__(self, solver, share: float, geom_landing: wp.array):
        self._functions, self._solver = solver._mujoco_warp, solver
        self._share, self._geom_landing = share, geom_landing

    def __getattr__(self, name: str):
        return getattr(self._functions, name)

    def step2(self, model, data) -> None:
        contact = data.contact
        wp.launch(
            _brake,
            dim=data.naconmax,
            inputs=[
                data.nacon,
                model.opt.timestep,
                contact.worldid,
                self._solver._speculative_clearance,
                contact.efc_address,
                contact.geom,
                self._geom_landing,
                self._share,
                data.efc.vel,
            ],
            outputs=[data.efc.aref],
            device=self._solver.device,
        )
        self._functions.step2(model, data)


def brake_early(solver, share: float, landing_speed: float, robot_landing_speed: float) -> None:
    """Make bodies land slowly that a predicted contact of ``solver`` slows down.

    Newton lets a body cover the whole gap to a surface within a substep, so it still arrives with up to its full speed.
    The contact that takes over then is soft: it lets a mug dropped at 1.4 m/s sink in by 2 mm, which is the thickness
    of a bin's floor. Instead a body may cover ``share`` of the gap per substep, plus what it moves at the landing speed
    [m/s]. The robot has its own: fingers that slow down in front of a light object push it away before they touch it.
    """
    geom_body, parent, joints = (
        getattr(solver.mjw_model, name).numpy() for name in ("geom_bodyid", "body_parentid", "body_jntnum")
    )
    # Objects are single bodies on the world. What hangs on another body, or carries one, is the robot.
    linked = parent > 0
    linked[parent[linked]] = True
    robot = linked & (np.arange(len(parent)) > 0)
    if not robot.any() or not joints[robot].any():
        raise RuntimeError("found no robot in the model")
    landing = np.where(robot[geom_body], robot_landing_speed, landing_speed).astype(np.float32)
    solver._mujoco_warp = _BrakingStep(solver, share, wp.array(landing, dtype=float, device=solver.device))


class RigidFingerSolver(MJWarpSolver):
    """Makes the couplings of the gripper's linkage rigid. Newton's importer gives them MuJoCo's soft default.

    With a soft outer knuckle a grip bends the fingers 0.3 rad apart. With soft inner fingers the pads do not stay
    parallel: a grip turns them 50 to 90 degrees apart, and the object is squeezed out.
    """

    overflowed: np.ndarray | None = None
    """Buffers that ran over since :meth:`take_overflow` was last called: a bit mask per env and one for the buffers all
    envs share. ``None`` unless the simulation runs with ``physics.debug_mode``."""

    def create_collision_pipeline(self, **kwargs) -> ThinWallCollisionPipeline:
        # As in Isaac Lab, which builds Newton's own pipeline here.
        kwargs["rigid_contact_max"] = max(self.native.model.rigid_contact_max or 0, self.native.get_max_contact_count())
        return ThinWallCollisionPipeline(self.native.model, lookahead_steps=self.cfg.lookahead_steps, **kwargs)

    def init_diagnostics(self, observables) -> None:
        super().init_diagnostics(observables)
        self.overflowed = np.zeros(self._overflow.size, dtype=np.int32)

    def check_step(self, debug: bool) -> None:
        """Keep what ran over in the last step. Isaac Lab would only log it, together with a line on every step."""
        if debug and self.overflowed is not None:
            self.overflowed |= self._overflow.numpy()
            self._overflow.zero_()

    def take_overflow(self) -> np.ndarray:
        """True per env in which contacts or constraints were dropped since the last call ``[N]``.

        Raises:
            RuntimeError: The simulation does not run with ``physics.debug_mode``, which collects it.
        """
        import mujoco_warp

        if self.overflowed is None:
            raise RuntimeError("set physics.debug_mode to find out whether contacts were dropped")
        # An iteration that stops at its limit drops nothing.
        limits = mujoco_warp.OverflowType.ITERATIONS | mujoco_warp.OverflowType.LS_ITERATIONS
        lost = (self.overflowed & ~int(limits)) != 0
        self.overflowed[:] = 0
        return lost[:-1] | lost[-1]

    def build(self, model, *args, **kwargs):
        import mujoco_warp

        lift_diagonal(self.cfg.diagonal_lift)
        solver = super().build(model, *args, **kwargs)
        cfg = self.cfg
        brake_early(solver, cfg.braking_share, cfg.landing_speed, cfg.robot_landing_speed)
        # A line search that stops at its limit is normal here, and would print two lines each time.
        solver.mjw_model.opt.warn_overflow &= ~mujoco_warp.OverflowType.LS_ITERATIONS
        joints = solver.mjc_eq_to_newton_joint_mimic.numpy()[0]
        names = {row: model.joint_label[joint].rsplit("/", 1)[-1] for row, joint in enumerate(joints) if joint >= 0}
        rows = [row for row, name in names.items() if name in COUPLED_JOINTS]
        missing = set(COUPLED_JOINTS) - set(names.values())
        if missing:
            raise RuntimeError(f"the robot has no mimic coupling on {', '.join(sorted(missing))}")
        for attribute, value in (
            (solver.mjw_model.eq_solref, self.cfg.coupling_solref),
            (solver.mjw_model.eq_solimp, self.cfg.coupling_solimp),
        ):
            values = attribute.numpy()
            values[:, rows] = value
            attribute.assign(values)
        return solver
