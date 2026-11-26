"""Desktop client settings from app/client.toml (VM URL, upload encoding, log level)."""
from __future__ import annotations

import sys
from ipaddress import ip_address
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

CLIENT_CONFIG_PATH = Path(__file__).resolve().parent / "client.toml"

_SCHEMA: dict[str, dict[str, type]] = {
    "app": {"log_level": str},
    "vm": {"direct_url": str, "timeout_sec": float, "health_timeout_sec": float},
    "predict": {"resize_width": int, "jpeg_quality": int},
}


def _toml_load_file(f: Any) -> dict:
    if sys.version_info >= (3, 11):
        import tomllib

        return tomllib.load(f)
    import tomli

    return tomli.load(f)


def _require(section: str, key: str, raw: Any, kind: type) -> Any:
    if kind is str:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{CLIENT_CONFIG_PATH} [{section}].{key} must be a non-empty string, got {raw!r}")
        return raw.strip()
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{CLIENT_CONFIG_PATH} [{section}].{key} must be a number, got {raw!r}")
    if kind is int:
        if isinstance(raw, float) and not raw.is_integer():
            raise ValueError(f"{CLIENT_CONFIG_PATH} [{section}].{key} must be an integer, got {raw!r}")
        return int(raw)
    return float(raw)


def _load_client_config() -> dict[str, dict[str, Any]]:
    with CLIENT_CONFIG_PATH.open("rb") as f:
        raw = _toml_load_file(f)
    extra_sections = set(raw) - set(_SCHEMA)
    missing_sections = set(_SCHEMA) - set(raw)
    if extra_sections:
        raise ValueError(f"{CLIENT_CONFIG_PATH} has unknown sections: {sorted(extra_sections)}")
    if missing_sections:
        raise ValueError(f"{CLIENT_CONFIG_PATH} missing required sections: {sorted(missing_sections)}")
    out: dict[str, dict[str, Any]] = {}
    for section, schema in _SCHEMA.items():
        values = raw[section]
        if not isinstance(values, dict):
            raise ValueError(f"{CLIENT_CONFIG_PATH} [{section}] must be a table")
        extra = set(values) - set(schema)
        missing = set(schema) - set(values)
        if extra:
            raise ValueError(f"{CLIENT_CONFIG_PATH} [{section}] has unknown keys: {sorted(extra)}")
        if missing:
            raise ValueError(f"{CLIENT_CONFIG_PATH} [{section}] missing required keys: {sorted(missing)}")
        out[section] = {key: _require(section, key, values[key], kind) for key, kind in schema.items()}
    return out


def _vm_netloc_host_port(hostname: str, port: int) -> str:
    try:
        if ip_address(hostname).version == 6:
            return f"[{hostname}]:{port}"
    except ValueError:
        pass
    return f"{hostname}:{port}"


def _normalize_vm_base_url(url: str) -> str:
    s = url.strip().rstrip("/")
    p = urlparse(s)
    if p.scheme:
        if p.scheme == "http" and p.hostname is not None and p.port is None:
            netloc = _vm_netloc_host_port(p.hostname, 8000)
            out = urlunparse(("http", netloc, p.path, p.params, p.query, p.fragment))
            return out.rstrip("/") or out
        return s
    synthetic = f"http://{s}"
    p2 = urlparse(synthetic)
    if p2.port is not None:
        return synthetic
    if p2.hostname is None:
        return synthetic
    netloc = _vm_netloc_host_port(p2.hostname, 8000)
    out = urlunparse(("http", netloc, p2.path, p2.params, p2.query, p2.fragment))
    return out.rstrip("/") or out


_CLIENT_CFG = _load_client_config()

VM_BASE_URL = _normalize_vm_base_url(_CLIENT_CFG["vm"]["direct_url"])
VM_TIMEOUT_SEC = _CLIENT_CFG["vm"]["timeout_sec"]
VM_HEALTH_TIMEOUT_SEC = _CLIENT_CFG["vm"]["health_timeout_sec"]
PREDICT_RESIZE_WIDTH = _CLIENT_CFG["predict"]["resize_width"]
PREDICT_JPEG_QUALITY = _CLIENT_CFG["predict"]["jpeg_quality"]
# Fixed default; use `python main.py --no-validate-response` to skip JSON shape checks.
PREDICT_VALIDATE_RESPONSE = True

LOG_LEVEL = _CLIENT_CFG["app"]["log_level"].upper()
DEBUG_CONSOLE_ENABLED = LOG_LEVEL == "DEBUG"
