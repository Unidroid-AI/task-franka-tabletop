# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Where scene files live: ``tabletop/1`` (``scenes/``) as before, ``tabletop/2`` (``tasks/``). No Isaac needed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "franka_tabletop"))

from franka_tabletop import axes
from franka_tabletop.scenes.composer import load_scene
from franka_tabletop.scenes.layout import SCHEMA_SCENES, SCHEMA_TASKS, bundle_schema, read_scene, scene_file

ENVIRONMENTS = ROOT.parent / "envhub" / "environments"


def _task(task_id: str, layout: str, background: str = "hall") -> dict:
    return {
        "task_id": task_id,
        "layout": layout,
        "background": background,
        "surface": "oak",
        "instruction": "Put a in the bin.",
        "success": {"op": "in_container", "objects": ["a"], "container": "bin"},
        "placements": [
            {"slot": "a", "name": "a", "kind": "item", "usd": "assets/a.usd", "size_m": [0.05, 0.05, 0.05],
             "position_m": [0.5, 0.0, 0.05], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]},
            {"slot": "bin", "name": "bin", "kind": "container", "usd": "assets/bin.usd", "size_m": [0.3, 0.2, 0.1],
             "position_m": [0.5, 0.2, 0.05], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]},
        ],
    }


def _tabletop2(root: Path, *tasks: dict, schema_line: str = "schema: tabletop/2") -> Path:
    (root / "manifest.yaml").write_text(f"id: tbg-test\nformat: isaac-eval\n{schema_line}\n", encoding="utf-8")
    (root / "tasks").mkdir()
    for task in tasks:
        (root / "tasks" / f"{task['task_id']}.json").write_text(json.dumps(task), encoding="utf-8")
    return root


def test_a_bundle_without_schema_keeps_scenes_files(tmp_path):
    assert bundle_schema(tmp_path) == SCHEMA_SCENES
    (tmp_path / "manifest.yaml").write_text("id: x\nscenes:\n- schema: tabletop/2\n", encoding="utf-8")
    assert bundle_schema(tmp_path) == SCHEMA_SCENES  # only a top-level key counts
    assert scene_file(tmp_path, "t", "s") == tmp_path / "scenes" / "t-s.json"


@pytest.mark.parametrize("line", ["schema: tabletop/2", "schema: 'tabletop/2'", 'schema: "tabletop/2"  # tbg'])
def test_the_schema_line_may_be_quoted_or_commented(tmp_path, line):
    (tmp_path / "manifest.yaml").write_text(f"id: x\n{line}\n", encoding="utf-8")
    assert bundle_schema(tmp_path) == SCHEMA_TASKS


def test_an_unknown_schema_is_refused(tmp_path):
    (tmp_path / "manifest.yaml").write_text("id: x\nschema: tabletop/9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tabletop/9"):
        bundle_schema(tmp_path)


def test_tabletop_2_reads_the_task_file_and_checks_its_layout(tmp_path):
    _tabletop2(tmp_path, _task("00000001__bin_a", "s000000_00007"))
    assert scene_file(tmp_path, "00000001__bin_a", "s000000_00007") == tmp_path / "tasks" / "00000001__bin_a.json"
    assert read_scene(tmp_path, "00000001__bin_a", "s000000_00007")["instruction"] == "Put a in the bin."
    assert read_scene(tmp_path, "00000002__absent", "s000000_00007") is None
    with pytest.raises(ValueError, match="s000000_00008"):
        read_scene(tmp_path, "00000001__bin_a", "s000000_00008")


def test_tabletop_2_scenes_load_and_get_axis_tags(tmp_path):
    _tabletop2(tmp_path, _task("00000001__bin_a", "s000000_00007", background="billiard_hall"))
    scene = load_scene(tmp_path, "00000001__bin_a", "s000000_00007")
    assert scene is not None
    assert [placement.slot for placement in scene.placements] == ["a", "bin"]
    assert axes.tags_for(tmp_path, "00000001__bin_a", "s000000_00007") == {
        "skill": "container",
        "horizon": "single",
        "clutter": "sparse",
        "scene": "billiard_hall",
    }
    assert axes.tags_for(tmp_path, "00000001__bin_a", "s000000_99999") == {}


@pytest.mark.parametrize("name", ["franka-tabletop-v0", "franka-tabletop-v1", "franka-tabletop-v0-v1"])
def test_frozen_bundles_read_the_same_scene_files_as_before(name):
    """The challenge on v0 and v1 must see byte-for-byte what it saw before schemas existed."""
    bundle = ENVIRONMENTS / name
    if not (bundle / "scenes").is_dir():
        pytest.skip(f"{name} is not checked out")
    assert bundle_schema(bundle) == SCHEMA_SCENES
    files = sorted((bundle / "scenes").glob("*.json"))
    assert files
    for path in files:
        before = json.loads(path.read_text(encoding="utf-8"))
        assert read_scene(bundle, before["task_id"], before["scene_id"]) == before, path.name


@pytest.mark.parametrize("name", ["franka-tabletop-v2", "franka-tabletop-v3"])
def test_real_tabletop_bench_gen_bundles_read_as_tabletop_2(name):
    bundle = ENVIRONMENTS / name
    if not (bundle / "tasks").is_dir() or bundle_schema(bundle) != SCHEMA_TASKS:
        pytest.skip(f"{name} is not checked out, or its headers predate tbg upgrade")
    files = sorted((bundle / "tasks").glob("*.json"))
    assert len(files) == 60
    for path in files:
        task = json.loads(path.read_text(encoding="utf-8"))
        assert read_scene(bundle, task["task_id"], task["layout"]) == task
        tags = axes.tags_for(bundle, task["task_id"], task["layout"])
        assert set(tags) == {"skill", "horizon", "clutter", "scene"}, path.name
        assert tags["scene"] == task["background"]
