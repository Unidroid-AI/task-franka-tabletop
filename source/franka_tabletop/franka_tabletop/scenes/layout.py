# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Where a benchmark bundle keeps the file of one scene.

The ``schema`` key of the bundle's ``manifest.yaml`` says how scene files are laid out:

* ``tabletop/1`` (the key is absent): ``scenes/<task_id>-<scene_id>.json``, one file per scene, which
  names its own ``scene_id``. ``franka-tabletop-v0`` and ``-v1`` use it.
* ``tabletop/2``: ``tasks/<task_id>.json``, one file per task, as tabletop-bench-gen writes it. The
  scene id is the task's ``layout``.

Keep this in step with ``isaac_eval.benchmark.manifest``, which reads the same key to build the task index.
This module imports neither Isaac nor torch.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SCHEMA_SCENES = "tabletop/1"
"""``scenes/<task_id>-<scene_id>.json``. The schema of a bundle whose manifest names none."""
SCHEMA_TASKS = "tabletop/2"
"""``tasks/<task_id>.json``, the scene id being the task's ``layout``."""
SCHEMAS = (SCHEMA_SCENES, SCHEMA_TASKS)

_SCHEMA_LINE = re.compile(r"^schema:[ \t]*(?P<value>[^#\n]*?)[ \t]*(?:#.*)?$", re.MULTILINE)


def bundle_schema(bundle: str | Path) -> str:
    """Return the scene layout a bundle declares.

    Only the top-level ``schema:`` line of ``manifest.yaml`` is read, so no YAML library is needed.
    A bundle without the key, or without a manifest, is ``tabletop/1``.

    Raises:
        ValueError: The manifest names a schema this package does not know.
    """
    manifest = Path(bundle) / "manifest.yaml"
    if not manifest.is_file():
        return SCHEMA_SCENES
    match = _SCHEMA_LINE.search(manifest.read_text(encoding="utf-8"))
    if match is None:
        return SCHEMA_SCENES
    schema = match.group("value").strip().strip("'\"")
    if schema not in SCHEMAS:
        raise ValueError(f"{manifest} declares schema {schema!r}; known: {', '.join(SCHEMAS)}")
    return schema


def scene_file(bundle: str | Path, task_id: str, scene_id: str, schema: str | None = None) -> Path:
    """Path of the file that describes one scene. The file may not exist.

    Args:
        bundle: Directory that holds ``manifest.yaml``.
        task_id: Task id from ``benchmark.yaml``.
        scene_id: Scene id of the job.
        schema: The bundle's schema, when the caller already read it.
    """
    schema = schema or bundle_schema(bundle)
    if schema == SCHEMA_TASKS:
        return Path(bundle) / "tasks" / f"{task_id}.json"
    return Path(bundle) / "scenes" / f"{task_id}-{scene_id}.json"


def read_scene(bundle: str | Path, task_id: str, scene_id: str) -> dict[str, Any] | None:
    """Return the parsed file of one scene, or None when the bundle has no such file.

    Raises:
        ValueError: The file is not a JSON object, or a ``tabletop/2`` task file names another layout.
    """
    schema = bundle_schema(bundle)
    path = scene_file(bundle, task_id, scene_id, schema)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a JSON object")
    if schema == SCHEMA_TASKS and str(payload.get("layout", "")) != scene_id:
        raise ValueError(f"{path} has layout {payload.get('layout')!r}, not scene {scene_id!r}")
    return payload
