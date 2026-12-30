# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An evaluation has no network, so the scene may name no file on a server."""

from pathlib import Path

import pytest

pytest.importorskip("isaaclab")


def _paths(cfg, name="", seen=None):
    """``(name, value)`` of every text value of a nested config."""
    seen = set() if seen is None else seen
    if isinstance(cfg, str):
        yield name, cfg
    elif isinstance(cfg, (list, tuple)):
        for index, item in enumerate(cfg):
            yield from _paths(item, f"{name}[{index}]", seen)
    elif isinstance(cfg, dict) or hasattr(cfg, "__dict__"):
        if id(cfg) in seen or isinstance(cfg, type):
            return
        seen.add(id(cfg))
        for key, item in (cfg if isinstance(cfg, dict) else vars(cfg)).items():
            yield from _paths(item, f"{name}.{key}", seen)


def test_the_scene_names_no_file_on_a_server():
    from franka_tabletop.env_cfg import TabletopSceneCfg

    scene = TabletopSceneCfg(num_envs=1, env_spacing=2.0)
    found = list(_paths(scene))
    assert any(name.endswith("usd_path") for name, _ in found)
    # Debug arrows are only drawn on request.
    assert [entry for entry in found if "://" in entry[1] and "visualizer_cfg" not in entry[0]] == []
    plane = scene.plane.spawn
    assert Path(plane.usd_path).is_file() and not plane.visible


def test_no_shipped_file_needs_a_server():
    from pxr import Sdf, UsdUtils

    import franka_tabletop

    files = sorted((Path(franka_tabletop.__file__).parent / "assets").rglob("*.usd*"))
    assert files
    online = []
    for file in files:
        UsdUtils.ModifyAssetPaths(Sdf.Layer.OpenAsAnonymous(str(file)), lambda path: online.append(path) or path)
    assert [path for path in online if "://" in path] == []
