"""Tiny helper for asking Prometheus simple questions."""
import os

import httpx

PROM_URL = os.getenv("PROM_URL", "http://localhost:9090")


def instant_query(
    promql: str, label: str = "container_name", at: float | None = None
) -> dict[str, float]:
    """Run a PromQL query (now, or at unix time `at`) and return {label value: number}."""
    params: dict[str, str | float] = {"query": promql}
    if at is not None:
        params["time"] = at
    resp = httpx.get(f"{PROM_URL}/api/v1/query", params=params, timeout=10)
    resp.raise_for_status()
    results = resp.json()["data"]["result"]
    return {r["metric"].get(label, "?"): float(r["value"][1]) for r in results}


def range_query(promql: str, start: int, end: int, step: int) -> list[tuple[int, float]]:
    """Run a range query that yields one series; return [(unix time, value)].

    Missing timestamps mean no data; NaN values (e.g. a quantile with no requests) are kept.
    """
    resp = httpx.get(
        f"{PROM_URL}/api/v1/query_range",
        params={"query": promql, "start": start, "end": end, "step": step},
        timeout=20,
    )
    resp.raise_for_status()
    results = resp.json()["data"]["result"]
    if not results:
        return []
    return [(int(float(t)), float(v)) for t, v in results[0]["values"]]


def range_query_by(promql: str, label: str, start: int, end: int,
                   step: int) -> dict[str, list[tuple[int, float]]]:
    """Run a range query that yields one series per `label` value: {value: [(time, number)]}."""
    resp = httpx.get(
        f"{PROM_URL}/api/v1/query_range",
        params={"query": promql, "start": start, "end": end, "step": step},
        timeout=30,
    )
    resp.raise_for_status()
    return {
        r["metric"].get(label, "?"): [(int(float(t)), float(v)) for t, v in r["values"]]
        for r in resp.json()["data"]["result"]
    }
