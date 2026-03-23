"""
Prometheus metrics: reports processed, cures found, LLM calls, cache hits, etc.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# In-memory counters; replace with prometheus_client when enabled
_metrics: dict[str, Any] = {
    "reports_processed_total": 0,
    "cure_findings_total": 0,
    "llm_calls_total": 0,
    "llm_cache_hits_total": 0,
    "llm_cache_misses_total": 0,
    "api_calls_total": 0,
    "api_errors_total": 0,
    "agents_active": 0,
    "simulation_cycles_total": 0,
}


def increment_reports_processed() -> None:
    _metrics["reports_processed_total"] += 1


def increment_cure_findings() -> None:
    _metrics["cure_findings_total"] += 1


def increment_llm_calls() -> None:
    _metrics["llm_calls_total"] += 1


def increment_llm_cache_hit() -> None:
    _metrics["llm_cache_hits_total"] += 1


def increment_llm_cache_miss() -> None:
    _metrics["llm_cache_misses_total"] += 1


def increment_api_calls() -> None:
    _metrics["api_calls_total"] += 1


def increment_api_errors() -> None:
    _metrics["api_errors_total"] += 1


def set_agents_active(n: int) -> None:
    _metrics["agents_active"] = n


def increment_simulation_cycles() -> None:
    _metrics["simulation_cycles_total"] += 1


def get_metrics() -> dict[str, Any]:
    """Return all metrics as dict."""
    return dict(_metrics)


def expose_prometheus(port: int = 9090) -> None:
    """Start Prometheus HTTP server (if prometheus_client installed)."""
    try:
        from prometheus_client import Counter, Gauge, start_http_server
        # Define Prometheus metrics
        reports_counter = Counter("reports_processed_total", "Total reports processed")
        cures_counter = Counter("cure_findings_total", "Total cure findings")
        llm_calls_counter = Counter("llm_calls_total", "Total LLM calls")
        llm_cache_hits_counter = Counter("llm_cache_hits_total", "LLM cache hits")
        llm_cache_misses_counter = Counter("llm_cache_misses_total", "LLM cache misses")
        api_calls_counter = Counter("api_calls_total", "Total API calls")
        api_errors_counter = Counter("api_errors_total", "Total API errors")
        agents_gauge = Gauge("agents_active", "Active agents")
        cycles_counter = Counter("simulation_cycles_total", "Total simulation cycles")

        # Sync from in-memory to Prometheus
        def sync_metrics():
            reports_counter._value._value = _metrics["reports_processed_total"]
            cures_counter._value._value = _metrics["cure_findings_total"]
            llm_calls_counter._value._value = _metrics["llm_calls_total"]
            llm_cache_hits_counter._value._value = _metrics["llm_cache_hits_total"]
            llm_cache_misses_counter._value._value = _metrics["llm_cache_misses_total"]
            api_calls_counter._value._value = _metrics["api_calls_total"]
            api_errors_counter._value._value = _metrics["api_errors_total"]
            agents_gauge.set(_metrics["agents_active"])
            cycles_counter._value._value = _metrics["simulation_cycles_total"]

        start_http_server(port)
        logger.info("Prometheus metrics server started on port %d", port)
        return sync_metrics
    except ImportError:
        logger.warning("prometheus_client not installed; metrics disabled")
        return None
