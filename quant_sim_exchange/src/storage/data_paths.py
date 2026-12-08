"""Resolve writable application data independently of bundled resources."""

import os
from pathlib import Path


def data_directory() -> Path:
    override = os.environ.get("SIMEX_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "data"
