"""A data-free lighting example using the packaged capability policy."""
from pathlib import Path
import json
import secrets
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from capability_policy import AuthorizationDenied, CapabilityPolicyService


def main():
    service = CapabilityPolicyService(secrets.token_bytes(32))
    issued = service.issue_token(
        app_id="lighting.example", purpose="automatic-lighting",
        recipient="local-lighting-service", ttl_seconds=60, query_budget=3,
    )
    print("A lighting service receives a capability for a binary region.")
    for grid in (3, 18):
        result = service.authorize_query(
            issued.token, caller_app_id="lighting.example",
            requested_purpose="automatic-lighting",
            requested_recipient="local-lighting-service",
            trusted_fine_grid_prediction=grid,
        )
        print("Released:", json.dumps(result, sort_keys=True))
    service.revoke(issued.token_id, actor_id="resident.example")
    try:
        service.authorize_query(
            issued.token, caller_app_id="lighting.example",
            requested_purpose="automatic-lighting",
            requested_recipient="local-lighting-service",
            trusted_fine_grid_prediction=3,
        )
    except AuthorizationDenied as error:
        print("After withdrawal:", str(error))
    else:
        raise AssertionError("A revoked capability must not authorize a query.")


if __name__ == "__main__":
    main()
