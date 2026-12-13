"""
Configuration Caching & Accelerator/Architecture Persistence.
============================================================

Handles persistent local filesystem caching and optional remote cloud sync,
ensuring verified optimal configurations can be loaded in zero seconds.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

LOCAL_CONFIG_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "configs", "hardware_configs.json")
)

_USER_CACHE_PATH = os.path.join(
    os.path.expanduser("~"), ".cache", "cerebro_v5", "hardware_configs.json"
)

_FALLBACK_PATHS = [
    LOCAL_CONFIG_PATH,
    os.path.join("configs", "hardware_configs.json"),
    os.path.join("checkpoints", "hardware_configs.json"),
]


def _resolve_persistent_cache_paths() -> List[str]:
    """Returns ordered search/mirror paths surviving fresh repo clones across sessions."""
    paths: List[str] = []
    env_file = os.environ.get("CEREBRO_AUTOTUNE_CACHE_PATH", "").strip()
    env_dir = os.environ.get("CEREBRO_AUTOTUNE_CACHE_DIR", "").strip()
    if env_file:
        paths.append(env_file)
    if env_dir:
        paths.append(os.path.join(env_dir, "hardware_configs.json"))
    paths.append(LOCAL_CONFIG_PATH)
    paths.append(_USER_CACHE_PATH)
    for p in _FALLBACK_PATHS:
        if p not in paths:
            paths.append(p)
    # Deduplicate preserving order
    seen = set()
    ordered: List[str] = []
    for p in paths:
        if not p:
            continue
        ap = os.path.abspath(p)
        if ap not in seen:
            seen.add(ap)
            ordered.append(p)
    return ordered


def _write_cache_entry(target_path: str, keys: List[str], device_signature: str, config: Dict[str, Any], quiet: bool = False) -> None:
    try:
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
        data = {}
        if os.path.exists(target_path) and os.path.getsize(target_path) > 2:
            try:
                with open(target_path, "r") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict):
                        data = loaded
            except Exception:
                data = {}
        for p_key in keys:
            if p_key not in data or not isinstance(data[p_key], dict):
                data[p_key] = {}
            data[p_key][device_signature] = config
        tmp_path = f"{target_path}.tmp.{os.getpid()}"
        with open(tmp_path, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, target_path)
    except Exception as e:
        if not quiet:
            print(f"⚠️ [AutoTuner] Could not write local config cache ({target_path}): {e}")


def load_local_hardware_config(
    preset_or_arch: str,
    device_signature: str,
    custom_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Loads cached configuration from local filesystem (including persistent checkpoint/user cache) if present."""
    norm_preset = (
        "v5_small"
        if preset_or_arch in ("tpu_v5e_1", "tpu_v6e_1", "tpu_v6e", "tpu", "v5_tpu")
        else ("v5_compact" if "compact" in preset_or_arch else preset_or_arch)
    )
    search_paths = [custom_path] if custom_path else _resolve_persistent_cache_paths()
    for p_key in [preset_or_arch, norm_preset]:
        for path in search_paths:
            if not path:
                continue
            try:
                if os.path.exists(path) and os.path.getsize(path) > 2:
                    with open(path, "r") as f:
                        data = json.load(f)
                        if p_key in data and device_signature in data[p_key]:
                            return data[p_key][device_signature]
            except Exception:
                pass
    return None


def save_local_hardware_config(
    preset_or_arch: str,
    device_signature: str,
    config: Dict[str, Any],
    custom_path: Optional[str] = None,
) -> None:
    """Saves verified configuration to local filesystem and mirrors to persistent session cache paths."""
    norm_preset = (
        "v5_small"
        if preset_or_arch in ("tpu_v5e_1", "tpu_v6e_1", "tpu_v6e", "tpu", "v5_tpu")
        else ("v5_compact" if "compact" in preset_or_arch else preset_or_arch)
    )
    keys = list(set([preset_or_arch, norm_preset]))
    if custom_path:
        _write_cache_entry(custom_path, keys, device_signature, config, quiet=False)
        return

    _write_cache_entry(LOCAL_CONFIG_PATH, keys, device_signature, config, quiet=False)
    # Mirror best-effort to persistent checkpoint/user cache so fresh repo clones reuse verified config in 0ms
    mirror_targets = []
    env_file = os.environ.get("CEREBRO_AUTOTUNE_CACHE_PATH", "").strip()
    env_dir = os.environ.get("CEREBRO_AUTOTUNE_CACHE_DIR", "").strip()
    if env_file:
        mirror_targets.append(env_file)
    if env_dir:
        mirror_targets.append(os.path.join(env_dir, "hardware_configs.json"))
    mirror_targets.append(_USER_CACHE_PATH)
    primary_abs = os.path.abspath(LOCAL_CONFIG_PATH)
    seen_mirrors = {primary_abs}
    for m_path in mirror_targets:
        m_abs = os.path.abspath(m_path)
        if m_abs not in seen_mirrors:
            seen_mirrors.add(m_abs)
            _write_cache_entry(m_path, keys, device_signature, config, quiet=True)


class HardwareConfigCache:
    """Object-oriented wrapper around local and remote configuration storage."""

    def __init__(self, cache_path: Optional[str] = None):
        self._explicit_path = cache_path
        self.cache_path = cache_path or LOCAL_CONFIG_PATH

    def load(self, preset_or_arch: str, device_signature: str) -> Optional[Dict[str, Any]]:
        return load_local_hardware_config(preset_or_arch, device_signature, custom_path=self._explicit_path)

    def save(self, preset_or_arch: str, device_signature: str, config: Dict[str, Any]) -> None:
        save_local_hardware_config(preset_or_arch, device_signature, config, custom_path=self._explicit_path)
