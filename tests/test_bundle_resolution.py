# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "franka_tabletop"))

udbench = pytest.importorskip("udbench")
from franka_tabletop.scenes.bundle import resolve_bundle_path  # noqa: E402

ENV_ID = "franka-tabletop-v4"


def _bundle(folder: Path, env_id: str = ENV_ID) -> Path:
    folder.mkdir(parents=True)
    (folder / "manifest.yaml").write_text(f"id: {env_id}\nversion: 1.0.0\nbenchmark: benchmark.yaml\n", encoding="utf-8")
    (folder / "benchmark.yaml").write_text("tasks: []\n", encoding="utf-8")
    return folder


def test_an_explicit_folder_comes_before_the_environment(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ISAAC_EVAL_BUNDLE_DIR", str(_bundle(tmp_path / "environment")))
    assert Path(resolve_bundle_path(ENV_ID)) == (tmp_path / "environment").resolve()
    explicit = _bundle(tmp_path / "explicit")
    assert Path(resolve_bundle_path(ENV_ID, explicit)) == explicit.resolve()


def test_a_bundle_with_another_id_is_refused(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ISAAC_EVAL_BUNDLE_DIR", raising=False)
    with pytest.raises(udbench.BundleError):
        resolve_bundle_path(ENV_ID, _bundle(tmp_path / "other", "franka-tabletop-v3"))


def test_a_missing_bundle_says_how_to_get_it(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ISAAC_EVAL_BUNDLE_DIR", raising=False)
    monkeypatch.setenv("UNIDROID_CACHE_DIR", str(tmp_path))
    with pytest.raises(udbench.BundleNotFound, match="udcli bench download"):
        resolve_bundle_path("franka-tabletop-nowhere")
    assert resolve_bundle_path(None) == ""
