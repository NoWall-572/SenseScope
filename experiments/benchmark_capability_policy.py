"""Microbenchmark the isolated capability enforcement path.

The measurements intentionally exclude model inference, BFM parsing, HTTP,
TLS, process scheduling, persistent storage, and distributed coordination.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from pathlib import Path
from typing import Callable, Dict, List

from capability_policy import AuthorizationDenied, CapabilityPolicyService


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ITERATIONS = 5_000


class MutableClock:
    def __init__(self, value: float):
        self.value = value

    def __call__(self) -> float:
        return self.value


def percentile(values: List[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def measure(operation: Callable[[], None], iterations: int = ITERATIONS) -> Dict[str, float]:
    samples_us: List[float] = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        operation()
        samples_us.append((time.perf_counter_ns() - start) / 1_000.0)
    return {
        "iterations": iterations,
        "median_us": statistics.median(samples_us),
        "p95_us": percentile(samples_us, 0.95),
        "p99_us": percentile(samples_us, 0.99),
        "mean_us": statistics.fmean(samples_us),
    }


def issue(service: CapabilityPolicyService, query_budget: int = 1):
    return service.issue_token(
        app_id="lighting.example",
        purpose="automatic-lighting",
        recipient="local-lighting-service",
        ttl_seconds=3_600,
        query_budget=query_budget,
    )


def query(service: CapabilityPolicyService, token: str) -> None:
    service.authorize_query(
        token,
        caller_app_id="lighting.example",
        requested_purpose="automatic-lighting",
        requested_recipient="local-lighting-service",
        trusted_fine_grid_prediction=17,
    )


def main() -> None:
    key = b"benchmark-only-key-material-32-bytes!"

    issue_service = CapabilityPolicyService(key)
    issue_latency = measure(lambda: issue(issue_service), iterations=2_000)

    allow_service = CapabilityPolicyService(key)
    allow_token = issue(allow_service, query_budget=ITERATIONS)
    allow_latency = measure(lambda: query(allow_service, allow_token.token))
    allowed_payload = {
        "profile": "hard_geofence",
        "policy_version": "row2-v1",
        "region": 1,
    }

    revoked_service = CapabilityPolicyService(key)
    revoked_token = issue(revoked_service, query_budget=ITERATIONS)
    revoked_service.revoke(revoked_token.token_id, actor_id="resident-owner")

    def revoked_query() -> None:
        try:
            query(revoked_service, revoked_token.token)
        except AuthorizationDenied as error:
            if error.reason != "revoked":
                raise

    revoked_latency = measure(revoked_query)

    expiry_clock = MutableClock(1_800_000_000.0)
    expired_service = CapabilityPolicyService(key, clock=expiry_clock)
    expired_token = expired_service.issue_token(
        app_id="lighting.example",
        purpose="automatic-lighting",
        recipient="local-lighting-service",
        ttl_seconds=1,
        query_budget=ITERATIONS,
    )
    expiry_clock.value += 1

    def expired_query() -> None:
        try:
            query(expired_service, expired_token.token)
        except AuthorizationDenied as error:
            if error.reason != "expired":
                raise

    expired_latency = measure(expired_query)

    example_event = allow_service.audit_log()[1]
    report = {
        "benchmark_scope": "in-process Python reference policy only",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "latency": {
            "issue_signed_token": issue_latency,
            "authorize_and_log_allowed_query": allow_latency,
            "deny_and_log_revoked_query": revoked_latency,
            "deny_and_log_expired_query": expired_latency,
        },
        "wire_size_lower_bounds": {
            "signed_capability_token_utf8_bytes": len(allow_token.token.encode("utf-8")),
            "hard_geofence_json_bytes": len(
                json.dumps(allowed_payload, separators=(",", ":")).encode("utf-8")
            ),
            "one_allowed_audit_event_json_bytes": len(
                json.dumps(example_event, separators=(",", ":")).encode("utf-8")
            ),
        },
        "semantics": {
            "expiry_boundary": "denied when now >= expires_at",
            "revocation_boundary": "subsequent authorization calls are denied after local state is marked revoked",
            "state_model": "thread-safe single-process memory; fail-closed but not continuity-preserving across restart; not multi-worker-safe",
            "audit_integrity": "HMAC-SHA256 linked events; detects exported-log modification or reordering when the key remains trusted",
        },
        "excluded_costs": [
            "BFM parsing and model inference",
            "HTTP or RPC serialization and routing",
            "TLS and caller authentication",
            "persistent or distributed state coordination",
            "secure key management",
            "operating-system and network scheduling",
        ],
    }
    RESULTS.mkdir(exist_ok=True)
    output = RESULTS / "capability_policy_benchmark.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
