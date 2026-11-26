"""Shared test isolation: caches/exports go to a per-test temp dir; pitcherd never binds a real port."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_app_data(tmp_path, monkeypatch):
    monkeypatch.setenv("FLA_DATA_DIR", str(tmp_path / "_fla_data"))
    monkeypatch.setenv("FLA_PITCHERD_PORT", "0")
    yield
    try:
        from fl_assistant import pitcherd

        pitcherd.reset_daemon_for_tests()
    except Exception:
        pass
