"""Isolated reference enforcement for a minimum-disclosure sensing capability.

Each instance maintains capability state and a receipt log in memory.

Production integration still needs authenticated administrative issuance,
persistent/distributed token state, secure key management, transport security,
and a trusted model-to-policy boundary.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import secrets
import threading
import time
from dataclasses import dataclass
from functools import wraps
from typing import Callable, Dict, List, Mapping, MutableMapping, Optional, Tuple


SUPPORTED_PROFILE = "hard_geofence"
SUPPORTED_POLICY_VERSION = "row2-v1"
TOKEN_TYPE = "SENSESCOPE-CAP"
PROHIBITED_OUTPUT_KEYS = frozenset(
    {
        "raw_bfm",
        "bfm",
        "csi",
        "fine_grid",
        "grid",
        "probability",
        "probabilities",
        "logit",
        "logits",
        "embedding",
        "representation",
        "features",
    }
)


class CapabilityError(ValueError):
    """Raised when an issuer asks for an unsupported or unsafe capability."""


class AuthorizationDenied(PermissionError):
    """Raised after a query has been denied and recorded in the audit log."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class IssuedCapability:
    token: str
    token_id: str
    expires_at: float


@dataclass
class _TokenState:
    remaining_budget: int
    revoked: bool = False
    last_allowed_at: Optional[float] = None


def _synchronized(method):
    """Serialize state transitions within one service process."""

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    if not isinstance(value, str) or not value:
        raise ValueError("empty base64url field")
    padding = "=" * (-len(value) % 4)
    return base64.b64decode(value + padding, altchars=b"-_", validate=True)


def _reject_duplicate_keys(pairs: List[Tuple[str, object]]) -> Dict[str, object]:
    result: Dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


class CapabilityPolicyService:
    """Fail-closed capability enforcement with an append-only in-memory audit.

    The state store intentionally lives in this service instance.  A production
    deployment must replace it with an atomic shared store before running more
    than one worker or relying on state across restarts.
    """

    def __init__(self, signing_key: bytes, clock: Callable[[], float] = time.time):
        if not isinstance(signing_key, bytes) or len(signing_key) < 32:
            raise ValueError("signing_key must contain at least 32 bytes")
        self._signing_key = signing_key
        self._clock = clock
        self._lock = threading.RLock()
        self._states: MutableMapping[str, _TokenState] = {}
        self._audit: List[Dict[str, object]] = []
        self._sequence = 0

    @_synchronized
    def issue_token(
        self,
        *,
        app_id: str,
        purpose: str,
        recipient: str,
        ttl_seconds: float,
        query_budget: int,
        min_interval_ms: int = 0,
        profile: str = SUPPORTED_PROFILE,
        policy_version: str = SUPPORTED_POLICY_VERSION,
    ) -> IssuedCapability:
        """Issue the only low-privilege profile supported by this reference."""
        self._require_nonempty("app_id", app_id)
        self._require_nonempty("purpose", purpose)
        self._require_nonempty("recipient", recipient)
        if profile != SUPPORTED_PROFILE:
            raise CapabilityError("unsupported_profile")
        if policy_version != SUPPORTED_POLICY_VERSION:
            raise CapabilityError("unsupported_policy_version")
        if not isinstance(ttl_seconds, (int, float)) or not math.isfinite(ttl_seconds):
            raise CapabilityError("invalid_ttl")
        if ttl_seconds <= 0:
            raise CapabilityError("invalid_ttl")
        if isinstance(query_budget, bool) or not isinstance(query_budget, int) or query_budget <= 0:
            raise CapabilityError("invalid_query_budget")
        if (
            isinstance(min_interval_ms, bool)
            or not isinstance(min_interval_ms, int)
            or min_interval_ms < 0
        ):
            raise CapabilityError("invalid_min_interval")

        now = float(self._clock())
        if not math.isfinite(now):
            raise CapabilityError("invalid_clock")
        token_id = secrets.token_hex(16)
        expires_at = now + float(ttl_seconds)
        claims: Dict[str, object] = {
            "token_id": token_id,
            "app_id": app_id,
            "purpose": purpose,
            "recipient": recipient,
            "profile": profile,
            "policy_version": policy_version,
            "issued_at": now,
            "expires_at": expires_at,
            "query_budget": query_budget,
            "min_interval_ms": min_interval_ms,
        }
        token = self._encode(claims)
        self._states[token_id] = _TokenState(remaining_budget=query_budget)
        self._append_audit(
            action="issue",
            decision="allowed",
            reason="issued",
            token_id=token_id,
            caller_app_id=app_id,
            profile=profile,
            policy_version=policy_version,
            remaining_budget=query_budget,
        )
        return IssuedCapability(token=token, token_id=token_id, expires_at=expires_at)

    @_synchronized
    def authorize_query(
        self,
        token: str,
        *,
        caller_app_id: str,
        requested_purpose: str,
        requested_recipient: str,
        trusted_fine_grid_prediction: int,
    ) -> Dict[str, object]:
        """Authorize a query and return only the fixed binary ID-partition label.

        ``trusted_fine_grid_prediction`` represents an internal model output. It
        must never be accepted from an untrusted application at integration time.
        """
        context: Dict[str, object] = {
            "token_id": None,
            "caller_app_id": caller_app_id,
            "profile": None,
            "policy_version": None,
            "remaining_budget": None,
        }
        try:
            claims = self._decode_and_validate(token)
            context.update(
                token_id=claims["token_id"],
                profile=claims["profile"],
                policy_version=claims["policy_version"],
            )
            token_id = str(claims["token_id"])
            state = self._states.get(token_id)
            if state is None:
                self._deny("unknown_token_state", context)
            context["remaining_budget"] = state.remaining_budget

            now = float(self._clock())
            if not math.isfinite(now):
                self._deny("invalid_clock", context)
            if now < float(claims["issued_at"]):
                self._deny("clock_before_issue", context)
            if now >= float(claims["expires_at"]):
                self._deny("expired", context)
            if state.revoked:
                self._deny("revoked", context)
            if claims["profile"] != SUPPORTED_PROFILE:
                self._deny("unsupported_profile", context)
            if claims["policy_version"] != SUPPORTED_POLICY_VERSION:
                self._deny("unsupported_policy_version", context)
            if claims["app_id"] != caller_app_id:
                self._deny("app_mismatch", context)
            if claims["purpose"] != requested_purpose:
                self._deny("purpose_mismatch", context)
            if claims["recipient"] != requested_recipient:
                self._deny("recipient_mismatch", context)
            if state.remaining_budget <= 0:
                self._deny("budget_exhausted", context)

            min_interval_seconds = int(claims["min_interval_ms"]) / 1000.0
            if (
                state.last_allowed_at is not None
                and now - state.last_allowed_at < min_interval_seconds
            ):
                self._deny("rate_limited", context)

            region = self._row2_geofence(trusted_fine_grid_prediction)
            state.remaining_budget -= 1
            state.last_allowed_at = now
            context["remaining_budget"] = state.remaining_budget
            output: Dict[str, object] = {
                "profile": SUPPORTED_PROFILE,
                "policy_version": SUPPORTED_POLICY_VERSION,
                "region": region,
            }
            if PROHIBITED_OUTPUT_KEYS.intersection(output):
                self._deny("unsafe_output_schema", context)
            self._append_audit(
                action="query",
                decision="allowed",
                reason="minimum_disclosure",
                delivered_view=SUPPORTED_PROFILE,
                delivered_region=region,
                **context,
            )
            return output
        except AuthorizationDenied:
            raise
        except Exception:
            # Parsing, signature, schema, type, and internal validation failures
            # all collapse to a single external reason to reduce oracle leakage.
            self._deny("invalid_token", context)
        raise AssertionError("unreachable")

    @_synchronized
    def revoke(self, token_id: str, *, actor_id: str) -> None:
        """Revoke known local state; caller authentication is an upstream duty."""
        self._require_nonempty("actor_id", actor_id)
        state = self._states.get(token_id)
        if state is None:
            raise CapabilityError("unknown_token_state")
        state.revoked = True
        self._append_audit(
            action="revoke",
            decision="allowed",
            reason="revoked",
            token_id=token_id,
            caller_app_id=actor_id,
            profile=None,
            policy_version=None,
            remaining_budget=state.remaining_budget,
        )

    @_synchronized
    def audit_log(self) -> List[Dict[str, object]]:
        """Return a defensive copy without exposing token material or raw BFM."""
        return json.loads(json.dumps(self._audit, ensure_ascii=False))

    @_synchronized
    def verify_audit_chain(self, events: Optional[Sequence[Mapping[str, object]]] = None) -> bool:
        """Verify sequence, linkage, and HMAC for an exported or local audit log."""
        candidate = list(self._audit if events is None else events)
        previous_hmac = "GENESIS"
        for expected_sequence, event in enumerate(candidate, 1):
            if not isinstance(event, Mapping):
                return False
            if event.get("sequence") != expected_sequence:
                return False
            if event.get("previous_event_hmac") != previous_hmac:
                return False
            supplied_hmac = event.get("event_hmac")
            if not isinstance(supplied_hmac, str):
                return False
            body = {key: value for key, value in event.items() if key != "event_hmac"}
            canonical = json.dumps(
                body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            expected_hmac = hmac.new(
                self._signing_key, b"audit-event\x00" + canonical, hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(supplied_hmac, expected_hmac):
                return False
            previous_hmac = supplied_hmac
        return True

    def _encode(self, claims: Mapping[str, object]) -> str:
        header = {"alg": "HS256", "typ": TOKEN_TYPE}
        header_part = _b64url_encode(
            json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        payload_part = _b64url_encode(
            json.dumps(claims, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        signing_input = f"{header_part}.{payload_part}".encode("ascii")
        signature = hmac.new(self._signing_key, signing_input, hashlib.sha256).digest()
        return f"{header_part}.{payload_part}.{_b64url_encode(signature)}"

    def _decode_and_validate(self, token: str) -> Dict[str, object]:
        if not isinstance(token, str):
            raise ValueError("token must be text")
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("token must contain three parts")
        header_part, payload_part, signature_part = parts
        signing_input = f"{header_part}.{payload_part}".encode("ascii")
        supplied_signature = _b64url_decode(signature_part)
        expected_signature = hmac.new(
            self._signing_key, signing_input, hashlib.sha256
        ).digest()
        if not hmac.compare_digest(supplied_signature, expected_signature):
            raise ValueError("signature mismatch")
        header = json.loads(
            _b64url_decode(header_part).decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
        claims = json.loads(
            _b64url_decode(payload_part).decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
        if header != {"alg": "HS256", "typ": TOKEN_TYPE}:
            raise ValueError("unsupported header")
        if not isinstance(claims, dict):
            raise ValueError("claims must be an object")
        required = {
            "token_id": str,
            "app_id": str,
            "purpose": str,
            "recipient": str,
            "profile": str,
            "policy_version": str,
            "issued_at": (int, float),
            "expires_at": (int, float),
            "query_budget": int,
            "min_interval_ms": int,
        }
        if set(claims) != set(required):
            raise ValueError("unexpected claim schema")
        for key, expected_type in required.items():
            value = claims[key]
            if isinstance(value, bool) or not isinstance(value, expected_type):
                raise ValueError(f"invalid claim type: {key}")
        for key in ("token_id", "app_id", "purpose", "recipient", "profile", "policy_version"):
            if not claims[key]:
                raise ValueError(f"empty claim: {key}")
        issued_at = float(claims["issued_at"])
        expires_at = float(claims["expires_at"])
        if not math.isfinite(issued_at) or not math.isfinite(expires_at):
            raise ValueError("invalid timestamps")
        if expires_at <= issued_at:
            raise ValueError("invalid validity interval")
        if claims["query_budget"] <= 0 or claims["min_interval_ms"] < 0:
            raise ValueError("invalid constraints")
        return claims

    @staticmethod
    def _row2_geofence(grid_id: int) -> int:
        if isinstance(grid_id, bool) or not isinstance(grid_id, int) or not 1 <= grid_id <= 25:
            raise ValueError("trusted grid prediction must be an integer from 1 to 25")
        row = (grid_id - 1) // 5
        return 0 if row < 2 else 1

    @staticmethod
    def _require_nonempty(name: str, value: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise CapabilityError(f"invalid_{name}")

    def _deny(self, reason: str, context: Mapping[str, object]) -> None:
        self._append_audit(
            action="query",
            decision="denied",
            reason=reason,
            delivered_view=None,
            delivered_region=None,
            **context,
        )
        raise AuthorizationDenied(reason)

    def _append_audit(self, **event: object) -> None:
        self._sequence += 1
        previous_hmac = (
            str(self._audit[-1]["event_hmac"]) if self._audit else "GENESIS"
        )
        safe_event = {
            "sequence": self._sequence,
            "timestamp": float(self._clock()),
            "previous_event_hmac": previous_hmac,
            **event,
        }
        if "token" in safe_event or PROHIBITED_OUTPUT_KEYS.intersection(safe_event):
            raise RuntimeError("unsafe audit schema")
        canonical = json.dumps(
            safe_event, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        safe_event["event_hmac"] = hmac.new(
            self._signing_key, b"audit-event\x00" + canonical, hashlib.sha256
        ).hexdigest()
        self._audit.append(safe_event)
