# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MuJoCo Warp solver with rigid couplings inside the gripper. Loaded when the simulation starts."""

from __future__ import annotations

from isaaclab_newton.physics.mjwarp_solver import MJWarpSolver

COUPLED_JOINTS = (
    "right_outer_knuckle_joint",
    "left_inner_finger_joint",
    "right_inner_finger_joint",
    "left_inner_finger_knuckle_joint",
    "right_inner_finger_knuckle_joint",
)


class RigidFingerSolver(MJWarpSolver):
    """Makes the couplings of the gripper's linkage rigid. Newton's importer gives them MuJoCo's soft default.

    With a soft outer knuckle a grip bends the fingers 0.3 rad apart. With soft inner fingers the pads do not stay
    parallel: a grip turns them 50 to 90 degrees apart, and the object is squeezed out.
    """

    def build(self, model, *args, **kwargs):
        solver = super().build(model, *args, **kwargs)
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
