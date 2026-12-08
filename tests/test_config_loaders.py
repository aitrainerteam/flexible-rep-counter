"""Config loaders read only their env var and fail closed; 3D imports do not need the 2D config."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from flexible_rep_counter.core.settings_3d import resolve_3d_config_path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(code: str, **env_overrides: str | None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True
    )


def test_3d_resolver_requires_env(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("FLEXIBLE_REP_COUNTER_3D_CONFIG", raising=False)
    monkeypatch.chdir(REPO_ROOT)
    with pytest.raises(RuntimeError, match="FLEXIBLE_REP_COUNTER_3D_CONFIG is not set"):
        resolve_3d_config_path()
    monkeypatch.setenv("FLEXIBLE_REP_COUNTER_3D_CONFIG", str(tmp_path / "missing.toml"))
    with pytest.raises(FileNotFoundError, match="FLEXIBLE_REP_COUNTER_3D_CONFIG is not a file"):
        resolve_3d_config_path()


def test_2d_settings_import_requires_env():
    unset = _run("import flexible_rep_counter.core.settings", FLEXIBLE_REP_COUNTER_CONFIG=None)
    assert unset.returncode != 0
    assert "FLEXIBLE_REP_COUNTER_CONFIG is not set" in unset.stderr
    missing = _run(
        "import flexible_rep_counter.core.settings",
        FLEXIBLE_REP_COUNTER_CONFIG=str(REPO_ROOT / "configs" / "missing.toml"),
    )
    assert missing.returncode != 0
    assert "FLEXIBLE_REP_COUNTER_CONFIG is not a file" in missing.stderr


def test_3d_consumer_imports_without_2d_config():
    code = (
        "import sys\n"
        "from flexible_rep_counter import AngleRepCounterSession, load_3d_config\n"
        "from flexible_rep_counter.core.scalar_angle_selector import PRODUCT_ANGLE_KEYS\n"
        "AngleRepCounterSession(load_3d_config())\n"
        "assert 'flexible_rep_counter.core.settings' not in sys.modules\n"
    )
    result = _run(code, FLEXIBLE_REP_COUNTER_CONFIG=None)
    assert result.returncode == 0, result.stderr


def test_2d_session_loads_configured_file():
    from flexible_rep_counter import RepCounterSession
    from flexible_rep_counter.core import settings

    assert settings._resolve_rep_counter_toml() == (REPO_ROOT / "configs" / "yolo_2d.toml").resolve()
    assert settings.ANGLE_SELECTION_MIN_FRAMES == 24
    assert settings.DEFAULT_MIN_PEAK_DISTANCE_MS == 250.0
    assert settings.get_rep_modality_tuning_overrides(signal_unit="px")["minPeakDistanceMs"] == 200.0
    RepCounterSession(auto_started=True)


def test_3d_config_loads_min_peak_distance_ms():
    from flexible_rep_counter.core.settings_3d import load_3d_config

    cfg = load_3d_config(REPO_ROOT / "configs" / "nlf_3d.toml")
    assert cfg.min_peak_distance_ms == 250.0
    assert cfg.peak_detector_kwargs()["min_peak_distance_ms"] == 250.0


def test_client_config_has_no_engine_sections():
    from app import config

    assert config.VM_BASE_URL.startswith("http://")
    assert config.CLIENT_CONFIG_PATH == REPO_ROOT / "app" / "client.toml"
    assert not hasattr(config, "DEFAULT_HYSTERESIS")
