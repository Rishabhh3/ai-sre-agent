"""Tiny helper for asking Prometheus simple questions."""
import os

import httpx

PROM_URL = os.getenv("PROM_URL", "http://localhost:9090")


def instant_query(promql: str, label: str = "container_name") -> dict[str, float]:
    """Run a PromQL query and return {label value: number}."""
    resp = httpx.get(f"{PROM_URL}/api/v1/query", params={"query": promql}, timeout=10)
    resp.raise_for_status()
    results = resp.json()["data"]["result"]
    return {r["metric"].get(label, "?"): float(r["value"][1]) for r in results}