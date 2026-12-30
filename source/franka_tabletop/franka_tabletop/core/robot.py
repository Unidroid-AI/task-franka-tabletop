# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka arm with a 2F-85 gripper.

The file is packaged with the project (``scripts/build_robot.py``), so a run needs no download. Drives start from Isaac
Lab's own Franka and Robotiq sample; the comments give the reason wherever this scene needs another value.
"""

from __future__ import annotations

import math

from isaaclab_newton.sim.schemas import MujocoCollisionCfg, NewtonArticulationCfg

import isaaclab.sim as sim_utils

from isaaclab_assets.robots.franka import FRANKA_ROBOTIQ_GRIPPER_CFG

from franka_tabletop.paths import packaged_asset
from franka_tabletop.core.newton import SOLIMP_SHAPE
from franka_tabletop.core.profile import CLOSED_RAD, DEFAULT, PhysicsProfile

ARM_JOINTS = [f"panda_joint{index}" for index in range(1, 8)]
FINGER_JOINT = "finger_joint"
"""Driven joint of the gripper; the other finger joints follow it."""

READY_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 5,
    "panda_joint3": 0.0,
    "panda_joint4": -4 * math.pi / 5,
    "panda_joint5": 0.0,
    "panda_joint6": 3 * math.pi / 5,
    "panda_joint7": 0.0,
    "finger_joint": 0.0,
    ".*_inner_finger_joint": 0.0,
    ".*_inner_finger_knuckle_joint": 0.0,
    ".*_outer_.*_joint": 0.0,
}
"""Ready pose [rad] with the gripper open. It is closed at :data:`CLOSED_RAD`."""

ARM_DRIVE = {"stiffness": 400.0, "damping": 80.0, "armature": 0.1}
"""Joint drives of the arm [N·m/rad, N·m·s/rad, kg·m²]. Without the armature the joint 1 drive barely holds near the
shoulder singularity (panda_joint2 near 0) and oscillates for seconds around a fixed target."""


def contact_props(profile: PhysicsProfile, condim: int = 6, **mujoco) -> list:
    """Collision settings of the robot and of every object. ``mujoco`` adds to the MuJoCo part.

    Contacts resist sliding and twisting with a ``condim`` of 4, and rolling too with 6.
    """
    contact = profile.contact
    solver = MujocoCollisionCfg(
        solref=(contact.response_s, 1.0), solimp=(*contact.impedance, *SOLIMP_SHAPE), condim=condim, **mujoco
    )
    return [sim_utils.UsdPhysicsCollisionCfg(), solver]


def finger_target(command, squeeze_rad: float):
    """Target [rad] of the driven finger joint for a gripper ``command`` array or tensor; 0 is open, 1 is closed.

    Closed lies ``squeeze_rad`` past the end stop, see :attr:`~franka_tabletop.core.profile.Gripper.squeeze_rad`.
    """
    return command * CLOSED_RAD + (command >= 1.0) * squeeze_rad


def franka_2f85(profile: PhysicsProfile = DEFAULT):
    """Articulation at the env origin."""
    gripper = profile.gripper
    source = FRANKA_ROBOTIQ_GRIPPER_CFG
    return source.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=source.init_state.replace(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), joint_pos=READY_JOINT_POS),
        spawn=source.spawn.replace(
            usd_path=packaged_asset("robots", "franka_robotiq_2f85.usd"),
            variants=None,
            activate_contact_sensors=True,
            # The robot decides the friction of what it holds.
            collision_props={"/.*": contact_props(profile, condim=4, priority=1)},
            articulation_props=[NewtonArticulationCfg(self_collision_enabled=False)],
        ),
        actuators={
            **source.actuators,
            "panda_shoulder": source.actuators["panda_shoulder"].replace(**ARM_DRIVE),
            "panda_forearm": source.actuators["panda_forearm"].replace(**ARM_DRIVE),
            # MuJoCo Warp enforces no joint speed limit. Effort over speed as damping gives the same top speed, and
            # leaves the grip force of a finger at rest unchanged.
            "gripper_drive": source.actuators["gripper_drive"].replace(
                stiffness=gripper.stiffness,
                damping=gripper.effort_nm / gripper.speed_rad_s,
                joint_effort_limit=gripper.effort_nm,
                joint_velocity_limit=gripper.speed_rad_s,
                armature=gripper.armature,
            ),
            "gripper_passive": source.actuators["gripper_passive"].replace(
                armature={
                    "right_outer_knuckle_joint": gripper.armature,
                    ".*_inner_finger_knuckle_joint": gripper.linkage_armature,
                }
            ),
        },
    )
