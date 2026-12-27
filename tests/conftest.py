"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def _drift_file(tmp_path, monkeypatch):
    """Tests never touch the user's stored clock drift (gnsslab.drift)."""
    monkeypatch.setenv("GNSSLAB_DRIFT_FILE", str(tmp_path / "drift.json"))
    # … nor the stored OSNMA root keys and key files
    monkeypatch.setenv("GNSSLAB_OSNMA_DIR", str(tmp_path / "osnma"))
    # … nor the view of the antenna learned from live runs
    from gnsslab import skyview
    monkeypatch.setattr(skyview, "default_path", lambda: str(tmp_path / "sky_view.json"))
