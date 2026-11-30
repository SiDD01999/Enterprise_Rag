import json
import os
import secrets
from typing import Dict, List, Optional, Tuple
from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

# Role -> allowed document access levels (RBAC hierarchy)
ROLE_ACCESS_LEVELS: Dict[str, Tuple[str, ...]] = {
    "admin": ("public", "internal", "confidential"),
    "member": ("public", "internal"),
    "viewer": ("public",),
}


class Tenant(BaseModel):
    """Represents an authenticated client/tenant and their RBAC role."""
    client_id: str
    tier: str
    rate_limit_per_minute: int
    role: str = "admin"
    allowed_access_levels: List[str] = ["public", "internal", "confidential"]


# Default provisioned API keys for development & testing
DEFAULT_API_KEYS: Dict[str, Dict] = {
    "dev-key-123": {
        "client_id": "dev_client",
        "tier": "free",
        "rate_limit_per_minute": 5,
        "role": "admin",
    },
    "enterprise-key-999": {
        "client_id": "enterprise_corp",
        "tier": "enterprise",
        "rate_limit_per_minute": 60,
        "role": "admin",
    },
    "enterprise-member-key": {
        "client_id": "enterprise_corp",
        "tier": "enterprise",
        "rate_limit_per_minute": 60,
        "role": "member",
    },
    "enterprise-viewer-key": {
        "client_id": "enterprise_corp",
        "tier": "enterprise",
        "rate_limit_per_minute": 60,
        "role": "viewer",
    },
    "test-api-key-ci": {
        "client_id": "ci_test_runner",
        "tier": "test",
        "rate_limit_per_minute": 1000,
        "role": "admin",
    },
}


def load_api_keys() -> Dict[str, Dict]:
    """Loads API key configurations from environment variable or defaults."""
    env_keys = os.getenv("API_KEYS_CONFIG")
    if env_keys:
        try:
            return json.loads(env_keys)
        except json.JSONDecodeError:
            pass
    return DEFAULT_API_KEYS


def get_tenant_for_api_key(api_key: Optional[str]) -> Tenant:
    """Verifies the API key using constant-time comparison to prevent timing attacks.
    
    Enterprise System Design Principle:
    Standard string equality (a == b) short-circuits on the first mismatched character,
    leaking byte-level timing differences. `secrets.compare_digest` takes equal time
    regardless of where the mismatch occurs.
    """
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": "UNAUTHORIZED",
                "detail": "Missing API Key. Provide 'X-API-Key' header.",
            },
        )

    keys_db = load_api_keys()

    for valid_key, tenant_data in keys_db.items():
        if secrets.compare_digest(api_key, valid_key):
            role = tenant_data.get("role", "admin")
            allowed = list(ROLE_ACCESS_LEVELS.get(role, ("public",)))
            return Tenant(
                client_id=tenant_data["client_id"],
                tier=tenant_data["tier"],
                rate_limit_per_minute=tenant_data["rate_limit_per_minute"],
                role=role,
                allowed_access_levels=allowed,
            )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={
            "error": "UNAUTHORIZED",
            "detail": "Invalid API Key.",
        },
    )


async def verify_api_key(api_key: Optional[str] = Security(API_KEY_HEADER)) -> Tenant:
    """FastAPI dependency enforcing API key authentication."""
    return get_tenant_for_api_key(api_key)
