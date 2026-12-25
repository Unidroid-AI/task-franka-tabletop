# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MuJoCo Warp solver with rigid couplings inside the gripper. Loaded when the simulation starts."""

from __future__ import annotations

import warp as wp
from isaaclab_newton.physics.mjwarp_solver import MJWarpSolver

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


class RigidFingerSolver(MJWarpSolver):
    """Makes the couplings of the gripper's linkage rigid. Newton's importer gives them MuJoCo's soft default.

    With a soft outer knuckle a grip bends the fingers 0.3 rad apart. With soft inner fingers the pads do not stay
    parallel: a grip turns them 50 to 90 degrees apart, and the object is squeezed out.
    """

    def build(self, model, *args, **kwargs):
        import mujoco_warp

        lift_diagonal(self.cfg.diagonal_lift)
        solver = super().build(model, *args, **kwargs)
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
