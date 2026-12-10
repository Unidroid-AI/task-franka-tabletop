# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Axis tags read from scene files. No Isaac needed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "franka_tabletop"))

from franka_tabletop import axes

REAL_BUNDLE = Path(os.environ.get("UNIDROID_CACHE_DIR") or Path.home() / ".unidroid" / "bench-cache") / "franka-tabletop-v0" / "bundle"


def _placements(*names: str) -> list[dict]:
    return [{"slot": name, "name": name, "kind": "item", "usd": f"assets/{name}.usd"} for name in names]


def _scene(success: dict, extra: int = 0, background: str = "home_office", named: tuple[str, ...] = ("a", "b", "bin")):
    return {
        "scene_id": "s",
        "task_id": "t",
        "background": background,
        "instruction": "do it",
        "success": success,
        "placements": _placements(*named, *[f"junk{i}" for i in range(extra)]),
    }


def test_leaf_in_container_is_single_container_and_counts_unnamed_placements():
    scene = _scene({"op": "in_container", "objects": ["a"], "container": "bin", "logical": "all"}, extra=2)
    assert axes.tags_of_scene(scene) == {
        "skill": "container", "horizon": "single", "clutter": "sparse", "scene": "home_office",
    }


@pytest.mark.parametrize(
    ("extra", "level"), [(0, "sparse"), (3, "sparse"), (4, "medium"), (9, "medium"), (10, "dense"), (30, "dense")]
)
def test_clutter_levels(extra, level):
    scene = _scene({"op": "on_top", "object": "a", "reference": "bin"}, extra=extra, named=("a", "bin"))
    assert axes.tags_of_scene(scene)["clutter"] == level


@pytest.mark.parametrize(
    ("success", "horizon"),
    [
        ({"op": "on_top", "object": "a", "reference": "bin"}, "single"),
        ({"op": "in_container", "objects": ["a", "b"], "container": "bin", "logical": "all"}, "multi"),
        ({"op": "in_container", "objects": ["a", "b", "c"], "container": "bin", "logical": "all"}, "many"),
        ({"op": "in_container", "objects": ["a", "b", "c", "d"], "container": "bin", "logical": "any"}, "single"),
        ({"op": "in_container", "objects": ["a", "b", "c", "d"], "container": "bin", "logical": "choose", "k": 2}, "multi"),
        ({"op": "in_container", "objects": ["a", "b", "c", "d"], "container": "bin", "logical": "choose", "k": 9}, "many"),
        ({"op": "in_order", "objects": ["a", "b"], "container": "bin"}, "many"),
        (
            {"op": "any", "checks": [
                {"op": "picked_up", "object": "a"}, {"op": "picked_up", "object": "b"}]},
            "single",
        ),
        (
            {"op": "all", "checks": [
                {"op": "stacked", "object": "a", "support": "b"}, {"op": "stacked", "object": "b", "support": "bin"}]},
            "multi",
        ),
        (
            {"op": "any", "checks": [
                {"op": "all", "checks": [{"op": "stacked", "object": "a", "support": "b"}] * 3},
                {"op": "all", "checks": [{"op": "stacked", "object": "b", "support": "a"}] * 2},
            ]},
            "multi",
        ),
    ],
)
def test_horizon_counts_what_must_get_done(success, horizon):
    assert axes.horizon_of(success) == horizon


def test_every_success_op_has_a_skill():
    """A new op in spec.py must be classified in axes.py, or its episodes silently fall into "other"."""
    from franka_tabletop import spec

    known = set(spec.OPS) | {"in_order", "choose"}  # parsed specially by spec._parse
    assert known <= set(axes._SKILL_OF_OP), f"unclassified ops: {sorted(known - set(axes._SKILL_OF_OP))}"
    assert set(axes._SKILL_OF_OP) <= known, f"ops spec.py does not know: {sorted(set(axes._SKILL_OF_OP) - known)}"
    assert set(axes._SKILL_OF_OP.values()) == {"container", "place_on", "other"}


@pytest.mark.parametrize(
    ("success", "skill"),
    [
        ({"op": "in_container", "objects": ["a"], "container": "bin"}, "container"),
        ({"op": "inside", "objects": ["a"], "container": "bin"}, "container"),
        ({"op": "on_top", "object": "a", "reference": "bin"}, "place_on"),
        ({"op": "in_order", "objects": ["a", "b"], "container": "bin"}, "container"),
        ({"op": "choose", "objects": ["a", "b"], "container": "bin", "k": 1}, "container"),
        ({"op": "upright", "objects": ["a"]}, "other"),
        ({"op": "picked_up", "object": "a"}, "other"),
        ({"op": "outside_and_on_surface", "objects": ["a"], "container": "bin"}, "other"),
        (
            {"op": "all", "checks": [
                {"op": "stacked", "object": "a", "support": "b"}, {"op": "stacked", "object": "b", "support": "bin"}]},
            "place_on",
        ),
        (
            {"op": "all", "checks": [
                {"op": "picked_up", "object": "a"},
                {"op": "in_container", "objects": ["b"], "container": "bin"},
                {"op": "in_container", "objects": ["a"], "container": "bin"},
            ]},
            "container",
        ),
        (
            {"op": "all", "checks": [{"op": "picked_up", "object": "a"}, {"op": "in_container", "objects": ["b"], "container": "bin"}]},
            "other",
        ),
    ],
)
def test_skill_follows_the_leaf_ops(success, skill):
    assert axes.skill_of(success) == skill


def test_background_becomes_a_slug():
    assert axes.tags_of_scene(_scene({"op": "on_top", "object": "a", "reference": "bin"}, background="Brown PhotoStudio"))[
        "scene"
    ] == "brown_photostudio"


def test_missing_or_odd_scene_files_give_no_tags(tmp_path: Path):
    assert axes.tags_for(None, "t", "s") == {}
    assert axes.tags_for(tmp_path, "t", "s") == {}
    (tmp_path / "scenes").mkdir()
    (tmp_path / "scenes" / "t-s.json").write_text("not json", encoding="utf-8")
    assert axes.tags_for(tmp_path, "t", "s") == {}
    (tmp_path / "scenes" / "t-s.json").write_text(json.dumps({"background": "lab"}), encoding="utf-8")
    assert axes.tags_for(tmp_path, "t", "s") == {"scene": "lab"}
    assert axes.tags_for(tmp_path, "../t", "s") == {}, "a task id never leaves the scenes folder"


def test_tags_for_reads_the_scene_file(tmp_path: Path):
    (tmp_path / "scenes").mkdir()
    scene = _scene({"op": "in_container", "objects": ["a", "b"], "container": "bin"}, extra=12, background="lab")
    (tmp_path / "scenes" / "t-s.json").write_text(json.dumps(scene), encoding="utf-8")
    assert axes.tags_for(tmp_path, "t", "s", "nominal") == {
        "skill": "container", "horizon": "multi", "clutter": "dense", "scene": "lab",
    }


def test_every_tag_is_a_slug_the_evaluator_accepts():
    import re

    scene = _scene({"op": "stacked", "object": "a", "support": "b"}, extra=1)
    for axis, level in axes.tags_of_scene(scene).items():
        assert axis in {"skill", "horizon", "clutter", "scene"}
        assert re.fullmatch(r"[a-z][a-z0-9_]{0,31}", level)


def test_the_module_imports_without_isaac_or_torch():
    code = (
        "import sys; sys.path.insert(0, r'%s'); import franka_tabletop.axes; "
        "bad = [m for m in ('isaaclab', 'isaacsim', 'torch', 'omni') if m in sys.modules]; "
        "sys.exit(1 if bad else 0)" % (ROOT / "source" / "franka_tabletop")
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


@pytest.mark.skipif(not (REAL_BUNDLE / "scenes").is_dir(), reason="franka-tabletop-v0 is not in the bench cache")
def test_the_real_v0_bundle_has_enough_episodes_on_every_level():
    levels: dict[str, Counter] = {}
    for scene_file in sorted((REAL_BUNDLE / "scenes").glob("*.json")):
        data = json.loads(scene_file.read_text(encoding="utf-8"))
        tags = axes.tags_for(REAL_BUNDLE, data["task_id"], data["scene_id"], "nominal")
        assert set(tags) == {"skill", "horizon", "clutter", "scene"}, scene_file.name
        for axis, level in tags.items():
            levels.setdefault(axis, Counter())[level] += 1
    assert {axis: dict(counts) for axis, counts in levels.items()} == {
        "skill": {"container": 34, "place_on": 16, "other": 10},
        "horizon": {"single": 30, "multi": 17, "many": 13},
        "clutter": {"sparse": 26, "medium": 16, "dense": 18},
        "scene": {"home_office": 30, "brown_photostudio": 30},
    }
