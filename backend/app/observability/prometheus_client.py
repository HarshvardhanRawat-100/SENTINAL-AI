from typing import Any

import httpx

from app.core.config import get_settings


def query_prometheus_instant(promql: str) -> list[dict[str, Any]]:
    """Query Prometheus instant API; returns empty list if Prometheus is unreachable."""
    base_url = get_settings().prometheus_url.rstrip("/")
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(f"{base_url}/api/v1/query", params={"query": promql})
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("status") == "success":
                return payload.get("data", {}).get("result", [])
    except Exception:
        pass
    return []


def get_prometheus_health() -> bool:
    """Return True if Prometheus server responds to /-/healthy."""
    base_url = get_settings().prometheus_url.rstrip("/")
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(f"{base_url}/-/healthy")
            return resp.status_code == 200
    except Exception:
        return False
