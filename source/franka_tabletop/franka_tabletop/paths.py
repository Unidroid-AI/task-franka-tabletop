# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Files shipped with this package, and the folder of files it computes."""

from __future__ import annotations

import os
from pathlib import Path

CACHE_DIR_ENV = "FRANKA_TABLETOP_CACHE_DIR"


def packaged_asset(*parts: str) -> str:
    """Path of a file under ``franka_tabletop/assets``."""
    return str(Path(__file__).resolve().parent.joinpath("assets", *parts))


def cache_dir() -> Path:
    """Folder of files that are slow to compute, ``~/.cache/franka_tabletop`` or ``$FRANKA_TABLETOP_CACHE_DIR``."""
    default = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "franka_tabletop"
    return Path(os.environ.get(CACHE_DIR_ENV) or default)
