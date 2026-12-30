# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Physics settings of the tabletop scene: one set of values for every project that simulates it.

A benchmark may carry its own values in the ``physics`` block of ``assets/stage.json``::

    {"engine": "newton-mjwarp", "profile": "franka-tabletop-newton-1", "rate_hz": 120, "solver": {"substeps": 4}}

What a block leaves out keeps the value of :data:`DEFAULT`. A block without ``engine`` was written for PhysX. Only its
``rate_hz`` is used, with as many substeps as keep the default step of the solver.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields, replace

ENGINE = "newton-mjwarp"
CLOSED_RAD = math.pi / 4
"""Position [rad] of the driven finger joint with the gripper closed; 0 is open."""


@dataclass(frozen=True)
class Solver:
    substeps: int = 3
    collide_every: int = 3
    """Substeps between two collision passes. One pass per physics step is enough: contacts exist before the surfaces
    meet (:attr:`Contact.lookahead_m`)."""
    iterations: int = 100
    ls_iterations: int = 15
    impratio: float = 100.0
    """Stiffness of friction over that of the normal force. At 10 a heavy object creeps out of the grip."""
    diagonal_lift: float = 5e-7
    """Share by which the diagonal of the Newton matrix is raised, for the search direction only. Objects pressed hard
    against each other make that matrix nearly singular in 32-bit floats: one step in ten of such a scene gave NaN.
    The solution stays the same. From 1e-6 on the solver needs more iterations."""


@dataclass(frozen=True)
class Contact:
    response_s: float = 0.0056
    """Time constant of a contact [s]. MuJoCo needs at least two substeps, which are 5.56 ms."""
    impedance: tuple[float, float] = (0.99, 0.999)
    """How firmly a contact is held, at the surface and further in. How deep the pads sink in grows with the grip force
    over the mass of the object. At (0.95, 0.99) that is over 1 mm for thin-walled ones."""
    max_friction: float = 1.0
    """Largest sliding friction of the finger pads, objects and tables. Their files give the pads and most objects 2, and
    some fruit up to 10, far above rubber on dry household things. Grips learned on that would slip on a real robot."""
    torsion_m: float = 0.005
    """Friction against twisting, as a radius [m]. The pads are rubber and touch over an area. Without it a hammer or
    a coffee pot held off its center turns in the grip."""
    rolling_m: float = 0.0005
    """Resistance to rolling between objects and what they lie on, as a radius [m]. Without it a can or a bottle that
    was laid down rolls away by itself."""
    lookahead_m: float = 0.04
    """Surfaces that would meet soon are slowed down from this distance on [m]. It covers a fall from 30 cm."""
    lookahead_steps: float = 2.0
    """How soon that is, in physics steps. The contact points of a surface that is still far away are up to 3 mm off, so
    a second collision pass has to come before they meet."""
    braking_share: float = 0.15
    """Share of the distance that such a surface may cover per substep. A contact is soft for its :attr:`response_s`:
    what arrives at speed sinks in by several millimeters, and through the floor of a bin."""
    landing_speed: float = 0.05
    """Speed [m/s] at which it may always close the distance, so that it does touch in the end."""
    robot_landing_speed: float = 0.15
    """The same for the robot. Fingers close at about this speed. Slowed down further, they push a light object away
    before they touch it."""


@dataclass(frozen=True)
class Gripper:
    speed_rad_s: float = 1.5
    """Top speed of the finger joint [rad/s]. A 2F-85 needs about 0.57 s for its stroke, which is 1.4 rad/s."""
    effort_nm: float = 16.5
    stiffness: float = 190.0
    """[N·m/rad]. The 17 of Isaac Lab's sample opens too slowly to let go of an object."""
    armature: float = 0.05
    """Of the two outer knuckles [kg·m²]."""
    linkage_armature: float = 0.001
    """Of the inner knuckles [kg·m²]."""
    coupling_s: float = 0.0056
    """Time constant of the couplings between the finger joints [s]."""
    coupling_impedance: tuple[float, float] = (0.95, 0.99)

    @property
    def squeeze_rad(self) -> float:
        """How far past the end stop the closed target lies [rad].

        The drive is a spring. With the target at the end stop it pressed a 4 mm wall with a fifth of its force. A real
        2F-85 presses with the same force at any width, and so does this drive from here on.
        """
        return self.effort_nm / self.stiffness


@dataclass(frozen=True)
class Shapes:
    voxel_m: float = 0.00075
    """Coarsest cell of a distance field [m]. An asset may ask for a finer one."""
    band_m: float = 0.003
    """Distance from the surface up to which a field is stored [m]."""
    edge_merge_m: float = 0.0002
    """Contacts are sought along the edges of a mesh. An edge this close [m] to the surface that a neighbour within
    10 times the distance covers is left out."""
    max_cells: int = 1024
    """Cells along the longest side of a field."""


@dataclass(frozen=True)
class Capacity:
    """Buffers per env. Contacts beyond them are dropped, which the solver reports as an overflow."""

    constraints: int = 14000
    contacts: int = 3000


@dataclass(frozen=True)
class PhysicsProfile:
    name: str = "franka-tabletop-newton-1"
    rate_hz: int = 120
    solver: Solver = field(default_factory=Solver)
    contact: Contact = field(default_factory=Contact)
    gripper: Gripper = field(default_factory=Gripper)
    shapes: Shapes = field(default_factory=Shapes)
    capacity: Capacity = field(default_factory=Capacity)

    def __post_init__(self):
        fastest = 2.0 / (self.rate_hz * self.solver.substeps)
        for name, value in (("contact.response_s", self.contact.response_s), ("gripper.coupling_s", self.gripper.coupling_s)):
            if value < fastest:
                raise ValueError(f"physics {name} is {value} s, but {self.solver.substeps} substeps need {fastest:.5f} s or more")

    @property
    def digest(self) -> str:
        """Hash of all values, for the record of a result."""
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


DEFAULT = PhysicsProfile()


def read_profile(block: dict | None) -> PhysicsProfile:
    """The profile of a stage's ``physics`` block.

    Raises:
        ValueError: The block is for another engine, or a key or value is not valid.
    """
    block = dict(block or {})
    if "engine" not in block:
        rate_hz = _value("rate_hz", block.get("rate_hz", DEFAULT.rate_hz), DEFAULT.rate_hz)
        substeps = math.ceil(DEFAULT.rate_hz * DEFAULT.solver.substeps / rate_hz)
        return replace(DEFAULT, rate_hz=rate_hz, solver=replace(DEFAULT.solver, substeps=substeps))
    engine = block.pop("engine")
    if engine != ENGINE:
        raise ValueError(f"this task simulates with {ENGINE}, but the benchmark was made for {engine}")
    values = {"name": block.pop("profile", DEFAULT.name)}
    known = {entry.name for entry in fields(PhysicsProfile)} - {"name"}
    if unknown := sorted(set(block) - known):
        raise ValueError(f"unknown physics settings: {', '.join(unknown)}")
    for key, given in block.items():
        default = getattr(DEFAULT, key)
        if key == "rate_hz":
            values[key] = _value(key, given, default)
            continue
        if not isinstance(given, dict):
            raise ValueError(f"physics.{key} must be a mapping")
        if unknown := sorted(set(given) - {entry.name for entry in fields(default)}):
            raise ValueError(f"unknown physics settings: {', '.join(f'{key}.{name}' for name in unknown)}")
        values[key] = replace(default, **{n: _value(f"{key}.{n}", v, getattr(default, n)) for n, v in given.items()})
    return PhysicsProfile(**values)


def _value(name: str, given, default):
    """``given`` in the type of ``default``. Every setting is a positive number, or a pair of them."""
    if isinstance(default, tuple):
        if not isinstance(given, (list, tuple)) or len(given) != len(default):
            raise ValueError(f"physics.{name} must be {len(default)} numbers")
        return tuple(_value(name, a, b) for a, b in zip(given, default, strict=True))
    kinds = int if isinstance(default, int) else (int, float)
    if isinstance(given, bool) or not isinstance(given, kinds) or not given > 0:
        raise ValueError(f"physics.{name} must be a positive {'integer' if kinds is int else 'number'}, got {given!r}")
    return type(default)(given)
