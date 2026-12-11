from __future__ import annotations

from pathlib import Path
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(autouse=True)
def trading_domain_without_login(request, monkeypatch):
    if "real_auth" in request.fixturenames:
        return
    from src.terminal import app as terminal
    monkeypatch.setitem(terminal.app.dependency_overrides, terminal.require_user, lambda: None)
