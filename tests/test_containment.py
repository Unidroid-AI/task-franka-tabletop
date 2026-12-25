# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Containment: what counts as in a container, on a shelf, out of a container, and on top of a support."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from franka_tabletop.geometry import centerline_inside_length, rotation
from franka_tabletop.spec import spec_from_success
from franka_tabletop.success import Contacts, task_satisfied

# Pink spaghetti spoon and the scaled storage box from cooking_pick_pasta_tool.
SPOON = (0.315996, 0.06029, 0.040158)
HOLDER = (0.12836, 0.098834, 0.185406)
CUBE = (0.0625,) * 3
# Open-top bin: x and y in [0.375, 0.625] m, floor at z = 0.
BIN = ((0.5, 0.0, 0.0625), (0.25, 0.25, 0.125))


def _pose(pos, size, quat=(1.0, 0.0, 0.0, 0.0)):
    from franka_tabletop.geometry import from_box

    pose = {
        "pos": np.array([pos], dtype=np.float64),
        "quat": np.array([quat], dtype=np.float64),
        "geometry": from_box(size),
    }
    pose["initial_pos"], pose["initial_quat"] = pose["pos"], pose["quat"]
    return pose


def _met(success, poses):
    spec = spec_from_success("t", success, 40.0, {name: name for name in poses})
    return task_satisfied(spec, poses, Contacts(), {})


def _tilt_from_vertical(degrees: float) -> tuple[float, float, float, float]:
    """wxyz rotation about y that sends local +x to ``degrees`` off world up, toward +x."""
    half = 0.5 * np.deg2rad(degrees - 90.0)
    return (float(np.cos(half)), 0.0, float(np.sin(half)), 0.0)


def _spoon_in_holder(degrees: float) -> dict:
    """Spoon whose lower end sits on the holder floor, leaning ``degrees`` off vertical."""
    quat = _tilt_from_vertical(degrees)
    axis = rotation(quat)[:, 0]
    half_z = HOLDER[2] / 2.0
    center = np.array([0.0, 0.0, -half_z]) + axis * (SPOON[0] / 2.0)
    return {
        "pink_spaghetti_spoon": _pose(center, SPOON, quat),
        "storage_box_01": _pose((0.0, 0.0, 0.0), HOLDER),
    }


def _in_holder(poses) -> bool:
    block = {"op": "in_container", "object": "pink_spaghetti_spoon", "container": "storage_box_01"}
    return _met(block, poses)


def test_hull_center_still_decides_a_compact_object():
    block = {"op": "in_container", "object": "cube", "container": "bin"}
    bin_pose = _pose(*BIN)

    def at(x, z=0.09375):
        return {"cube": _pose((x, 0.0, z), CUBE), "bin": bin_pose}

    assert _met(block, at(0.5))
    assert _met(block, at(0.625))
    assert not _met(block, at(0.640625))
    assert not _met(block, at(0.5, z=-0.03125))
    assert not _met({**block, "op": "enclosed"}, at(0.5, z=1.0))


def test_an_object_on_the_rim_is_not_in_the_container():
    block = {"op": "in_container", "object": "cube", "container": "bin"}
    spec = spec_from_success("t", block, 70.0, {"cube": "cube", "bin": "bin"})
    bin_pose = _pose(*BIN)
    rim_z = BIN[0][2] + BIN[1][2] / 2.0
    on_rim = Contacts(touch={("cube", "bin"): True}, force={("cube", "bin"): np.array([0.0, 0.0, 2.0])})

    def at(x, bottom):
        return {"cube": _pose((x, 0.0, bottom + CUBE[2] / 2.0), CUBE), "bin": bin_pose}

    def met(poses, contacts=on_rim):
        return task_satisfied(spec, poses, contacts, {})

    # The center is over the opening in every case, so the reference rule accepts all of them.
    assert met(at(0.5, 0.0))
    # Resting on the rim: the container carries it, with none of it below the rim.
    assert not met(at(0.58, rim_z))
    # A fifth of the volume below the rim is the least at which the walls hold it.
    assert met(at(0.5, rim_z - 0.25 * CUBE[2]))
    assert not met(at(0.5, rim_z - 0.15 * CUBE[2]))
    # On a pile of the contents, above the rim: the container does not touch it.
    assert met(at(0.5, rim_z + 0.05), Contacts())
    # On the pile and leaning on the rim.
    assert not met(at(0.5, rim_z + 0.05))


def test_inside_fraction_counts_the_volume_within_the_closed_hull():
    from franka_tabletop.geometry import inside_fraction

    bin_pose, cube = _pose(*BIN), _pose((0.5, 0.0, 0.0), CUBE)
    identity = (1.0, 0.0, 0.0, 0.0)

    def share(z):
        planes = bin_pose["geometry"].planes_full
        return inside_fraction(cube["geometry"], (0.5, 0.0, z), identity, bin_pose["pos"][0], identity, planes)

    assert share(0.0625) == 1.0
    assert share(0.5) == 0.0
    assert share(0.125) == pytest.approx(0.5, abs=0.05)


def _shelf_cloud(boards: int):
    """Surface samples and normals of ``boards`` level boards, 0.3 m square and 0.2 m apart, on four posts."""
    grid = np.stack(np.meshgrid(np.arange(-0.15, 0.1501, 0.005), np.arange(-0.15, 0.1501, 0.005)), -1).reshape(-1, 2)
    points, normals = [], []
    for board in range(boards):
        for z, normal in ((0.2 * board, -1.0), (0.2 * board + 0.01, 1.0)):
            points.append(np.column_stack([grid, np.full(len(grid), z)]))
            normals.append(np.tile([0.0, 0.0, normal], (len(grid), 1)))
    return np.concatenate(points), np.concatenate(normals)


def test_deck_count_tells_shelving_from_a_bin():
    from franka_tabletop.geometry import deck_count

    up = np.array([0.0, 0.0, 1.0])
    assert deck_count(*_shelf_cloud(1), up) == 1
    assert deck_count(*_shelf_cloud(3), up) == 3
    # A bin: a floor, and a rim 0.02 m wide around the opening, 0.1 m up.
    floor, normals = _shelf_cloud(1)
    rim = floor[(np.abs(floor[:, :2]).max(axis=1) > 0.13) & (floor[:, 2] > 0.0)] + np.array([0.0, 0.0, 0.1])
    points = np.concatenate([floor, rim])
    assert deck_count(points, np.concatenate([normals, np.tile([0.0, 0.0, 1.0], (len(rim), 1))]), up) == 1


def test_shelving_has_to_carry_the_object():
    block = {"op": "in_container", "object": "cube", "container": "rack"}
    spec = spec_from_success("t", block, 70.0, {"cube": "cube", "rack": "rack"})
    rack = {**_pose((0.0, 0.0, 0.25), (0.3, 0.3, 0.5)), "decks": 3}
    # Under the lowest board, on the table: within the rack's hull, as the reference rule asks, but not on a shelf.
    poses = {"cube": _pose((0.0, 0.0, 0.03125), CUBE), "rack": rack}
    carried = Contacts(force={("cube", "rack"): np.array([0.0, 0.0, 2.0])})
    brushed = Contacts(force={("cube", "rack"): np.array([2.0, 0.0, 0.0])})
    assert task_satisfied(spec, poses, carried, {})
    assert not task_satisfied(spec, poses, brushed, {})
    assert not task_satisfied(spec, poses, Contacts(), {})


def test_an_object_resting_on_the_container_is_not_out_of_it():
    bin_pose = _pose(*BIN)
    poses = {"cube": _pose((0.7, 0.0, 0.2), CUBE), "bin": bin_pose}
    on_table = {("cube", "surface"): np.array([0.0, 0.0, 2.0])}
    on_rim = {**on_table, ("cube", "bin"): np.array([0.0, 0.0, 1.0])}
    for op in ("outside", "outside_and_on_surface"):
        spec = spec_from_success("t", {"op": op, "object": "cube", "container": "bin"}, 70.0, {"cube": "cube", "bin": "bin"})
        assert task_satisfied(spec, poses, Contacts(force=on_table), {})
        assert not task_satisfied(spec, poses, Contacts(force=on_rim), {})


def test_an_object_leaning_on_the_table_is_not_on_top():
    from franka_tabletop.success import required_pairs

    plate = _pose((0.0, 0.0, 0.01), (0.3, 0.3, 0.02))
    poses = {"cube": _pose((0.0, 0.0, 0.05125), CUBE), "plate": plate}
    names = {"cube": "cube", "plate": "plate"}
    on_plate = {("cube", "plate"): np.array([0.0, 0.0, 2.0])}
    leaning = {**on_plate, ("cube", "surface"): np.array([0.0, 0.0, 1.0])}
    for op, key in (("on_top", "support"), ("stacked", "support")):
        spec = spec_from_success("t", {"op": op, "object": "cube", key: "plate"}, 70.0, names)
        touch = {("cube", "plate"): True}
        assert ("cube", "surface") in required_pairs(spec)
        assert task_satisfied(spec, poses, Contacts(touch=touch, force=on_plate), {})
        assert not task_satisfied(spec, poses, Contacts(touch=touch, force=leaning), {})


def test_a_seated_rod_counts_when_its_center_is_outside_the_wall():
    # 0.5 m rod, 0.25 m opening. The center is past the wall and 0.2 m of the shaft is inside.
    rod = (0.5, 0.03125, 0.03125)
    poses = {"rod": _pose((0.16, 0.0, 0.0), rod), "bin": _pose((0.0, 0.0, 0.0), (0.25, 0.25, 0.25))}
    block = {"op": "in_container", "object": "rod", "container": "bin"}
    assert _met(block, poses)
    assert not _met({**block, "op": "enclosed"}, poses)
    assert not _met({**block, "op": "outside"}, poses)


def test_a_short_tip_and_a_shaft_above_the_lid_do_not_count():
    rod = (0.5, 0.03125, 0.03125)
    holder = _pose((0.0, 0.0, 0.0), (0.25, 0.25, 0.25))
    block = {"op": "in_container", "object": "rod", "container": "bin"}
    tip = {"rod": _pose((0.34, 0.0, 0.0), rod), "bin": holder}
    above = {"rod": _pose((0.16, 0.0, 0.25), rod), "bin": holder}
    assert not _met(block, tip)
    assert not _met(block, above)


def test_a_slender_center_above_the_rim_does_not_use_the_open_column():
    rod = (0.5, 0.03125, 0.03125)
    quat = _tilt_from_vertical(0.0)
    assert np.allclose(rotation(quat)[:, 0], (0.0, 0.0, 1.0), atol=1e-6)
    poses = {"rod": _pose((0.0, 0.0, 0.4), rod, quat), "bin": _pose((0.0, 0.0, 0.0), (0.25, 0.25, 0.25))}
    block = {"op": "in_container", "object": "rod", "container": "bin"}
    seated = centerline_inside_length(
        poses["rod"]["geometry"],
        poses["rod"]["pos"],
        poses["rod"]["quat"],
        poses["bin"]["pos"],
        poses["bin"]["quat"],
        poses["bin"]["geometry"].planes_full,
    )
    assert seated == 0.0
    assert not _met(block, poses)
    assert not _met({**block, "op": "enclosed"}, poses)


def test_a_slender_center_inside_a_short_cavity_is_not_enough():
    # The center sits in the cavity, but the cavity is shorter than 35% of the rod.
    rod = (1.0, 0.02, 0.02)
    poses = {"rod": _pose((0.0, 0.0, 0.0), rod), "bin": _pose((0.0, 0.0, 0.0), (0.25, 0.25, 0.25))}
    block = {"op": "in_container", "object": "rod", "container": "bin"}
    assert not _met(block, poses)


def test_a_stubby_object_keeps_the_hull_center_test():
    holder = _pose((0.0, 0.0, 0.0), (0.25, 0.25, 0.25))
    block = {"op": "in_container", "object": "item", "container": "bin"}
    # Longest edge is 2.4 times the next, under the 3x slender cut, and past the wall.
    stubby = {"item": _pose((0.2, 0.0, 0.0), (0.3, 0.125, 0.125)), "bin": holder}
    assert not _met(block, stubby)
    assert _met(block, {"item": _pose((0.0, 0.0, 0.0), (0.3, 0.125, 0.125)), "bin": holder})


def test_inside_requires_every_hull_vertex_in_the_closed_hull():
    holder = _pose((0.0, 0.0, 0.0), (0.25, 0.25, 0.25))
    block = {"op": "inside", "object": "carton", "container": "bin"}
    # The carton fills the cavity. Corners on the faces still count.
    flush = {"carton": _pose((0.0, 0.0, 0.0), (0.25, 0.25, 0.25)), "bin": holder}
    assert _met(block, flush)
    # The center is inside, but the top corners are past the lid.
    poking = {"carton": _pose((0.0, 0.0, 0.1), (0.1, 0.1, 0.1)), "bin": holder}
    assert not _met(block, poking)
    assert _met({**block, "op": "enclosed"}, poking)
    assert not _met({**block, "tolerance": 0.5}, poking)
    # Same crate orientation as recycle_cartons_vertical_crate: the mouth faces world -X.
    crate = _pose((0.0, 0.0, 0.0), (0.2, 0.2, 0.2), (0.5, -0.5, -0.5, 0.5))
    seated = {"carton": _pose((-0.02, 0.0, 0.0), (0.04, 0.04, 0.04)), "bin": crate}
    proud = {"carton": _pose((-0.15, 0.0, 0.0), (0.04, 0.04, 0.04)), "bin": crate}
    side = {"op": "inside", "object": "carton", "container": "bin"}
    assert _met(side, seated)
    assert not _met(side, proud)


def test_vertical_crate_scores_inside():
    import json

    source = Path(__file__).resolve().parents[2]
    bundles = [source / "envhub" / "environments" / "franka-tabletop-rl-v8", source / "franka-tabletop-rl-v8"]
    paths = [bundle / "tasks" / "recycle_cartons_vertical_crate.json" for bundle in bundles]
    path = next((path for path in paths if path.is_file()), None)
    if path is None:
        pytest.skip("franka-tabletop-rl-v8 bundle not found")
    task = json.loads(path.read_text(encoding="utf-8"))
    names = {"milk_carton": "milk_carton", "orange_juice_carton": "orange_juice_carton", "container_a01": "container_a01"}
    spec = spec_from_success(task["task_id"], task["success"], 90.0, names)
    assert task["success"]["op"] == "inside"
    assert [goal.op for goal in spec.check.goals] == ["inside", "inside"]
    assert all(goal.detach and goal.target == "container_a01" for goal in spec.check.goals)


def test_pasta_spoon_leaning_in_the_holder():
    """A 30 degree lean seats more than 35% of the spoon. A 45 degree lean does not."""
    shallow = _spoon_in_holder(30.0)
    steep = _spoon_in_holder(45.0)
    assert _in_holder(shallow)
    assert not _in_holder(steep)
    assert not _met(
        {"op": "enclosed", "object": "pink_spaghetti_spoon", "container": "storage_box_01"},
        shallow,
    )


def _brute_force_contained(item, item_pos, item_quat, container_pos, container_quat, planes):
    from franka_tabletop.geometry import to_world

    world = to_world(item_pos, item_quat, item.hull_vertices)
    local = (world - np.asarray(container_pos, dtype=np.float64)) @ rotation(container_quat)
    return bool(np.max(local @ planes[:, :3].T + planes[:, 3]) <= 0.0)


def test_hull_contained_matches_the_brute_force_definition_on_mesh_hulls():
    from franka_tabletop.geometry import from_points, hull_contained

    rng = np.random.default_rng(7)

    def blob(scale):
        points = rng.normal(size=(400, 3))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        return from_points(points * np.array(scale))

    container = blob((0.12, 0.10, 0.08))
    item = blob((0.04, 0.03, 0.05))
    seen = set()
    for _ in range(600):
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        # Spread poses from far outside to deep inside so both outcomes and every shortcut occur.
        offset = rng.uniform(-0.2, 0.2, size=3) * rng.choice([0.05, 0.5, 1.0])
        got = hull_contained(item, offset, quat, np.zeros(3), (1.0, 0.0, 0.0, 0.0), container.planes_full)
        want = _brute_force_contained(item, offset, quat, np.zeros(3), (1.0, 0.0, 0.0, 0.0), container.planes_full)
        assert got == want
        seen.add(got)
    assert seen == {True, False}
