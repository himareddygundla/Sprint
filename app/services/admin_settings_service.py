from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict


BASE_DIR = Path(__file__).resolve().parents[2]
SETTINGS_PATH = BASE_DIR / "data" / "admin_settings.json"


DEFAULT_ADMIN_SETTINGS: Dict[str, Any] = {
    "store": {
        "store_name": "Fashion Hub Store",
        "support_email": "support@fashionhub.local",
        "currency": "INR",
        "timezone": "Asia/Calcutta",
        "low_stock_threshold": 15,
    },
    "preferences": {
        "theme": "system",
        "sidebar_default": "expanded",
        "dashboard_density": "comfortable",
        "analytics_refresh_seconds": 60,
    },
    "notifications": {
        "email_alerts": True,
        "low_stock_alerts": True,
        "order_alerts": True,
        "security_alerts": True,
        "weekly_digest": False,
    },
    "security": {
        "session_timeout_minutes": 30,
        "require_strong_passwords": True,
        "notify_on_new_login": True,
    },
}


def _deep_merge(defaults: Dict[str, Any], saved: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(defaults)
    for key, value in (saved or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class AdminSettingsService:
    def load(self) -> Dict[str, Any]:
        if not SETTINGS_PATH.exists():
            return deepcopy(DEFAULT_ADMIN_SETTINGS)
        try:
            return _deep_merge(DEFAULT_ADMIN_SETTINGS, json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
        except Exception:
            return deepcopy(DEFAULT_ADMIN_SETTINGS)

    def save_section(self, section: str, values: Dict[str, Any]) -> Dict[str, Any]:
        if section not in DEFAULT_ADMIN_SETTINGS:
            raise ValueError(f"Unknown settings section: {section}")
        current = self.load()
        allowed = DEFAULT_ADMIN_SETTINGS[section]
        cleaned = {}
        for key, default_value in allowed.items():
            if key not in values:
                cleaned[key] = current[section].get(key, default_value)
                continue
            cleaned[key] = self._coerce(values[key], default_value)
        current[section] = cleaned
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")
        return current

    @staticmethod
    def _coerce(value: Any, default_value: Any) -> Any:
        if isinstance(default_value, bool):
            if isinstance(value, str):
                return value.lower() in {"1", "true", "on", "yes", "enabled"}
            return bool(value)
        if isinstance(default_value, int):
            try:
                return max(0, int(value))
            except (TypeError, ValueError):
                return default_value
        return str(value).strip()


admin_settings_service = AdminSettingsService()
