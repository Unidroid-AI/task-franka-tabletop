# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""How the scored task sets up Newton. None of these tests starts a simulation."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "source" / "franka_tabletop" / "franka_tabletop"
sys.path.insert(0, str(PACKAGE.parent))


def test_nothing_needs_isaac_sim_or_nepher():
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            names += [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            for name in names:
                assert name.split(".")[0] not in ("omni", "isaacsim", "isaaclab_physx", "nepher"), f"{path}: {name}"


def test_a_physx_benchmark_is_refused():
    pytest.importorskip("isaaclab_newton")
    from franka_tabletop.env_cfg import stage_profile

    for stage in ({}, {"physics": {"rate_hz": 120, "solver_position_iterations": 16}}):
        with pytest.raises(ValueError, match="made for PhysX"):
            stage_profile(stage)


def test_the_benchmark_sets_the_physics_but_not_the_control_rate():
    pytest.importorskip("isaaclab_newton")
    from franka_tabletop.core.profile import DEFAULT
    from franka_tabletop.env_cfg import TabletopBenchmarkEnvCfg, apply_physics, stage_profile

    cfg = TabletopBenchmarkEnvCfg()
    assert (cfg.decimation, cfg.sim.dt) == (8, 1.0 / 120.0)
    assert cfg.run_info["physics_profile"] == DEFAULT.digest
    block = {"engine": "newton-mjwarp", "rate_hz": 240, "contact": {"torsion_m": 0.004}}
    apply_physics(cfg, stage_profile({"physics": block}))
    assert (cfg.decimation, cfg.sim.dt, cfg.sim.render_interval) == (16, 1.0 / 240.0, 16)
    assert cfg.physics_profile.contact.torsion_m == 0.004
    assert cfg.run_info["physics_profile"] == cfg.physics_profile.digest != DEFAULT.digest


def test_a_gripper_command_is_open_or_closed_with_full_force():
    torch = pytest.importorskip("torch")
    pytest.importorskip("isaaclab_newton")
    from franka_tabletop.core.eval_env import _snap_gripper

    action = torch.zeros((3, 8))
    action[:, 7] = torch.tensor([0.2, 0.5, 0.6])
    snapped = _snap_gripper(action, 0.1)
    assert snapped[:, 7].tolist() == pytest.approx([0.0, 0.0, np.pi / 4 + 0.1])
    assert action[2, 7] == pytest.approx(0.6)  # the brain's own array stays as it is


def test_contact_columns_are_matched_by_name():
    torch = pytest.importorskip("torch")
    pytest.importorskip("isaaclab_newton")
    from franka_tabletop.core.contact import pair_forces
    from franka_tabletop.geometry import SURFACE_SLOT

    matrix = torch.zeros((1, 1, 2, 3))
    matrix[0, 0, 0, 2], matrix[0, 0, 1, 2] = 1.0, 2.0
    data = SimpleNamespace(force_matrix_w=SimpleNamespace(torch=matrix))
    scene = {"contact_obj0": SimpleNamespace(data=data, filter_object_names=["table", "obj1"])}
    forces = pair_forces(scene, {"obj0": ("obj1", SURFACE_SLOT)})
    assert forces[("obj0", "obj1")][0, 2] == 2.0
    assert forces[("obj0", SURFACE_SLOT)][0, 2] == 1.0
    with pytest.raises(ValueError, match="do not match"):
        pair_forces(scene, {"obj0": ("obj2",)})


def test_a_camera_on_the_robot_follows_it():
    """Isaac Lab reads a camera's pose only after a reset unless the camera asks for more."""
    pytest.importorskip("isaaclab_ov")
    from isaaclab.sensors import CameraCfg

    from franka_tabletop.core import sensors

    cameras = [make() for name, make in vars(sensors).items() if name.endswith("_camera")]
    assert len(cameras) == 4 and all(isinstance(camera, CameraCfg) for camera in cameras)
    for camera in cameras:
        assert camera.update_latest_camera_pose == ("/Robot/" in camera.prim_path), camera.prim_path


def test_the_time_limit_does_not_reset_an_env_before_it_is_scored(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("isaaclab_newton")
    from franka_tabletop.core import eval_env

    base, resets = eval_env.TabletopEvalEnv.__mro__[1], []
    monkeypatch.setattr(base, "_reset_idx", lambda self, ids: resets.append(ids.tolist()))
    monkeypatch.setattr(base, "__del__", lambda self: None, raising=False)
    monkeypatch.setattr(base, "device", "cpu", raising=False)
    env = object.__new__(eval_env.TabletopEvalEnv)
    env._frozen = torch.tensor([False, True, False])
    env._stepping = True
    env._reset_idx(torch.tensor([0, 1, 2]))
    assert resets == []
    env._stepping = False
    env._reset_idx(torch.tensor([0, 1, 2]))
    assert resets == [[0, 2]]
