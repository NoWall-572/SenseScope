"""Contract tests for the isolated SenseScope capability policy reference."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
import unittest

from capability_policy import (
    AuthorizationDenied,
    CapabilityError,
    CapabilityPolicyService,
    PROHIBITED_OUTPUT_KEYS,
)


class FakeClock:
    def __init__(self, value: float = 1_800_000_000.0):
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class CapabilityPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.service = CapabilityPolicyService(b"k" * 32, clock=self.clock)

    def issue(self, **overrides):
        values = {
            "app_id": "lighting.example",
            "purpose": "automatic-lighting",
            "recipient": "local-lighting-service",
            "ttl_seconds": 60,
            "query_budget": 3,
            "min_interval_ms": 0,
        }
        values.update(overrides)
        return self.service.issue_token(**values)

    def query(self, token: str, grid: int = 1, **overrides):
        values = {
            "caller_app_id": "lighting.example",
            "requested_purpose": "automatic-lighting",
            "requested_recipient": "local-lighting-service",
            "trusted_fine_grid_prediction": grid,
        }
        values.update(overrides)
        return self.service.authorize_query(token, **values)

    def assert_denied(self, reason: str, token: str, **kwargs) -> None:
        with self.assertRaises(AuthorizationDenied) as caught:
            self.query(token, **kwargs)
        self.assertEqual(caught.exception.reason, reason)

    def test_valid_query_returns_only_hard_geofence(self) -> None:
        issued = self.issue()
        upper = self.query(issued.token, grid=1)
        lower = self.query(issued.token, grid=25)
        self.assertEqual(upper, {"profile": "hard_geofence", "policy_version": "row2-v1", "region": 0})
        self.assertEqual(lower["region"], 1)
        self.assertFalse(PROHIBITED_OUTPUT_KEYS.intersection(upper))

    def test_budget_exhaustion_fails_closed_and_denial_does_not_underflow(self) -> None:
        issued = self.issue(query_budget=2)
        self.query(issued.token)
        self.query(issued.token)
        self.assert_denied("budget_exhausted", issued.token)
        self.assertEqual(self.service.audit_log()[-1]["remaining_budget"], 0)

    def test_exact_expiry_boundary_is_denied(self) -> None:
        issued = self.issue(ttl_seconds=10)
        self.clock.advance(10)
        self.assert_denied("expired", issued.token)

    def test_revocation_stops_future_output(self) -> None:
        issued = self.issue()
        self.query(issued.token)
        self.service.revoke(issued.token_id, actor_id="resident-owner")
        self.assert_denied("revoked", issued.token)

    def test_tampered_or_malformed_token_is_denied_without_token_or_grid_in_log(self) -> None:
        issued = self.issue()
        header, payload, signature = issued.token.split(".")
        replacement = "A" if payload[-1] != "A" else "B"
        tampered = f"{header}.{payload[:-1]}{replacement}.{signature}"
        for invalid in (tampered, "not-a-compact-token"):
            with self.subTest(token_shape=invalid.count(".") + 1):
                self.assert_denied("invalid_token", invalid)
                serialized = json.dumps(self.service.audit_log()[-1])
                self.assertNotIn(invalid, serialized)
                self.assertNotIn("fine_grid", serialized)

    def test_app_purpose_and_recipient_are_bound(self) -> None:
        issued = self.issue()
        self.assert_denied("app_mismatch", issued.token, caller_app_id="analytics.example")
        self.assert_denied("purpose_mismatch", issued.token, requested_purpose="occupancy-analytics")
        self.assert_denied("recipient_mismatch", issued.token, requested_recipient="cloud-vendor")

    def test_rate_limit_denial_preserves_budget(self) -> None:
        issued = self.issue(query_budget=2, min_interval_ms=1_000)
        self.query(issued.token)
        self.assert_denied("rate_limited", issued.token)
        self.clock.advance(1.0)
        self.query(issued.token)
        self.assertEqual(self.service.audit_log()[-1]["remaining_budget"], 0)

    def test_clock_rollback_is_denied(self) -> None:
        issued = self.issue()
        self.clock.advance(-1)
        self.assert_denied("clock_before_issue", issued.token)

    def test_invalid_internal_grid_fails_closed_without_budget_loss(self) -> None:
        issued = self.issue(query_budget=1)
        self.assert_denied("invalid_token", issued.token, grid=0)
        self.query(issued.token, grid=1)

    def test_unsupported_release_profiles_cannot_be_issued(self) -> None:
        for profile in ("probability", "representation", "raw_bfm"):
            with self.subTest(profile=profile):
                with self.assertRaises(CapabilityError):
                    self.issue(profile=profile)

    def test_every_attempt_has_one_ordered_audit_event_and_safe_schema(self) -> None:
        issued = self.issue(query_budget=1)
        baseline = len(self.service.audit_log())
        self.query(issued.token)
        self.assert_denied("budget_exhausted", issued.token)
        log = self.service.audit_log()
        self.assertEqual(len(log) - baseline, 2)
        self.assertEqual([event["sequence"] for event in log], list(range(1, len(log) + 1)))
        for event in log:
            self.assertNotIn("token", event)
            self.assertFalse(PROHIBITED_OUTPUT_KEYS.intersection(event))

    def test_unknown_token_state_is_denied_by_another_service_instance(self) -> None:
        issued = self.issue()
        other = CapabilityPolicyService(b"k" * 32, clock=self.clock)
        with self.assertRaises(AuthorizationDenied) as caught:
            other.authorize_query(
                issued.token,
                caller_app_id="lighting.example",
                requested_purpose="automatic-lighting",
                requested_recipient="local-lighting-service",
                trusted_fine_grid_prediction=1,
            )
        self.assertEqual(caught.exception.reason, "unknown_token_state")

    def test_concurrent_queries_cannot_overspend_budget(self) -> None:
        issued = self.issue(query_budget=10)

        def attempt(_: int) -> str:
            try:
                self.query(issued.token)
                return "allowed"
            except AuthorizationDenied as error:
                return error.reason

        with ThreadPoolExecutor(max_workers=16) as executor:
            decisions = list(executor.map(attempt, range(64)))
        self.assertEqual(decisions.count("allowed"), 10)
        self.assertEqual(decisions.count("budget_exhausted"), 54)
        query_events = [
            event for event in self.service.audit_log() if event["action"] == "query"
        ]
        self.assertEqual(len(query_events), 64)
        self.assertEqual(query_events[-1]["remaining_budget"], 0)

    def test_audit_hmac_chain_detects_reordering_and_tampering(self) -> None:
        issued = self.issue()
        self.query(issued.token)
        self.assertTrue(self.service.verify_audit_chain())
        exported = self.service.audit_log()
        tampered = json.loads(json.dumps(exported))
        tampered[-1]["reason"] = "rewritten"
        self.assertFalse(self.service.verify_audit_chain(tampered))
        reordered = list(reversed(exported))
        self.assertFalse(self.service.verify_audit_chain(reordered))


if __name__ == "__main__":
    unittest.main(verbosity=2)
