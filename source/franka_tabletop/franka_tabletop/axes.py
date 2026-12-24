# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Axis tags of a benchmark episode, read from the scene file of its task.

``isaac-eval`` calls :func:`tags_for` for every (task, scene, variant) of a benchmark and reports the success
rate per tag. Tags are informational: they never change an episode, a seed or the score.

This module reads the scene file only (the ``background``, the ``success`` block and the ``placements``), wherever
the bundle's schema puts it (see :mod:`franka_tabletop.scenes.layout`). It must stay free of Isaac, torch and the
rest of this package, :mod:`~franka_tabletop.scenes.layout` aside, so that the evaluation orchestrator, which never
starts the simulator, can import it.

======================  ==================================================================================
Axis                    Levels and rule
======================  ==================================================================================
``skill``               ``container`` (in_container, inside, enclosed, in_order, choose), ``place_on``
                        (on_top, stacked), ``other`` (upright, on_side, picked_up, outside, centered, ...). A
                        composite check takes its most common leaf skill; the first leaf breaks ties.
``horizon``             Things the episode must get done: ``single`` (1), ``multi`` (2), ``many`` (3 or
                        more, or any ordered check). ``all`` adds its parts, ``any`` needs the cheapest part,
                        ``choose k`` needs k.
``clutter``             Placements that no success check mentions: ``sparse`` (at most 3), ``medium``
                        (4 to 9), ``dense`` (10 or more).
``scene``               The scene's ``background``.
======================  ==================================================================================
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from .scenes.layout import read_scene

_SLUG = re.compile(r"[^a-z0-9]+")
_COMPOSITES = ("all", "any", "choose")
# Every success op is listed, so a new op in spec.py fails tests/test_axes.py until it is classified here (an op
# missing at run time still counts, as "other"). ``in_order`` and ``choose`` check containers: spec.py parses them
# into ``in_container`` goals. Composites (all, any, choose with checks) take the skill of their leaves.
_SKILL_OF_OP = {
    "in_container": "container",
    "inside": "container",
    "enclosed": "container",
    "in_order": "container",
    "choose": "container",
    "on_top": "place_on",
    "stacked": "place_on",
    "outside": "other",
    "outside_and_on_surface": "other",
    "on_side": "other",
    "upright": "other",
    "picked_up": "other",
    "centered": "other",
}
_NAME_KEYS = ("object", "objects", "container", "reference", "support", "target", "surface", "require_contact_with")

SPARSE_MAX = 3
MEDIUM_MAX = 9
SINGLE_MAX = 1
MULTI_MAX = 2


def tags_for(bundle_dir: str | Path | None, task_id: str, scene_id: str, variant: str = "nominal") -> dict[str, str]:
    """Axis tags of one task, or ``{}`` when its scene file is missing or has no success block."""
    if bundle_dir is None:
        return {}
    scene = _read_scene(Path(bundle_dir), task_id, scene_id)
    if scene is None:
        return {}
    return tags_of_scene(scene)


def tags_of_scene(scene: dict[str, Any]) -> dict[str, str]:
    """Axis tags from an already loaded scene file."""
    tags: dict[str, str] = {}
    success = scene.get("success")
    if isinstance(success, dict) and success:
        tags["skill"] = skill_of(success)
        tags["horizon"] = horizon_of(success)
        placements = scene.get("placements")
        if isinstance(placements, list):
            tags["clutter"] = clutter_of(success, placements)
    background = scene.get("background")
    if isinstance(background, str) and background:
        slug = _SLUG.sub("_", background.lower()).strip("_")
        if slug and slug[0].isalpha():
            tags["scene"] = slug[:32]
    return tags


# ---------------------------------------------------------------- success block


def _is_composite(block: dict[str, Any]) -> bool:
    return str(block.get("op", "")) in _COMPOSITES and isinstance(block.get("checks"), list)


def _leaves(block: dict[str, Any]) -> list[dict[str, Any]]:
    if _is_composite(block):
        found: list[dict[str, Any]] = []
        for child in block["checks"]:
            if isinstance(child, dict):
                found.extend(_leaves(child))
        return found
    return [block]


def _names(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return []


def skill_of(success: dict[str, Any]) -> str:
    """``container``, ``place_on`` or ``other``, from the ops of the leaf checks."""
    skills = [_SKILL_OF_OP.get(str(leaf.get("op", "")), "other") for leaf in _leaves(success)]
    if not skills:
        return "other"
    counts = Counter(skills)
    best = max(counts.values())
    return next(skill for skill in skills if counts[skill] == best)


def _needed(block: dict[str, Any]) -> tuple[int, bool]:
    """``(things to get done, any ordered check)`` of a check."""
    if _is_composite(block):
        parts = [_needed(child) for child in block["checks"] if isinstance(child, dict)]
        if not parts:
            return 1, False
        ordered = any(flag for _, flag in parts)
        counts = sorted(count for count, _ in parts)
        op = str(block["op"])
        if op == "any":
            return counts[0], ordered
        if op == "choose":
            k = _int(block.get("k"), 1)
            return max(1, sum(counts[: max(1, k)])), ordered
        return max(1, sum(counts)), ordered
    names = _names(block.get("objects", block.get("object")))
    total = max(1, len(names))
    op = str(block.get("op", ""))
    logical = str(block.get("logical", "all"))
    if op == "in_order":
        return total, True
    if logical == "any":
        return 1, False
    if logical == "choose":
        return max(1, min(total, _int(block.get("k"), 1))), False
    return total, False


def horizon_of(success: dict[str, Any]) -> str:
    """``single``, ``multi`` or ``many``."""
    count, ordered = _needed(success)
    if ordered or count > MULTI_MAX:
        return "many"
    return "single" if count <= SINGLE_MAX else "multi"


def clutter_of(success: dict[str, Any], placements: list[Any]) -> str:
    """``sparse``, ``medium`` or ``dense`` from the placements no success check names."""
    named: set[str] = set()
    for leaf in _leaves(success):
        for key in _NAME_KEYS:
            named.update(_names(leaf.get(key)))
    extra = 0
    for placement in placements:
        if not isinstance(placement, dict):
            continue
        if placement.get("slot") in named or placement.get("name") in named:
            continue
        extra += 1
    if extra <= SPARSE_MAX:
        return "sparse"
    return "medium" if extra <= MEDIUM_MAX else "dense"


# ---------------------------------------------------------------- files


def _int(value: Any, default: int) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else default


def _read_scene(bundle_dir: Path, task_id: str, scene_id: str) -> dict[str, Any] | None:
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", task_id) or not re.fullmatch(r"[A-Za-z0-9_.\-]+", scene_id):
        return None
    try:
        return read_scene(bundle_dir, task_id, scene_id)
    except (OSError, ValueError):
        return None
