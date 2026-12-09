"""
Amazon Cognito access-token verification for the chat API.

Every request to /api/chat must carry `Authorization: Bearer <access token>`
issued by the configured Cognito user pool. The token's signature, issuer,
app client, token type and expiry are all checked.

Configuration:
    COGNITO_USER_POOL_ID   e.g. us-east-2_AbC123
    COGNITO_APP_CLIENT_ID  the web app's client id
    REQUIRE_AUTH           "false" to turn checking off (local development only)

If REQUIRE_AUTH isn't "false" and the pool isn't configured, every request is
refused: a missing setting must never leave the API open.
"""

import os
from typing import Optional

import jwt
from fastapi import Header, HTTPException

USER_POOL_ID = os.getenv("COGNITO_USER_POOL_ID", "")
APP_CLIENT_ID = os.getenv("COGNITO_APP_CLIENT_ID", "")
AUTH_REQUIRED = os.getenv("REQUIRE_AUTH", "true").strip().lower() != "false"

_REGION = USER_POOL_ID.split("_")[0] if USER_POOL_ID else ""
ISSUER = f"https://cognito-idp.{_REGION}.amazonaws.com/{USER_POOL_ID}"

# Caches the pool's public signing keys; refetches when it sees an unknown key id
_jwks_client = jwt.PyJWKClient(f"{ISSUER}/.well-known/jwks.json", cache_keys=True) if USER_POOL_ID else None


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def require_user(authorization: Optional[str] = Header(default=None)) -> dict:
    """FastAPI dependency: returns the verified token claims, or raises 401."""
    if not AUTH_REQUIRED:
        return {"sub": "local-dev", "username": "local-dev"}

    if not (_jwks_client and APP_CLIENT_ID):
        print("ERROR: auth is required but COGNITO_USER_POOL_ID / COGNITO_APP_CLIENT_ID are not set")
        raise HTTPException(status_code=503, detail="Authentication is not configured")

    if not authorization or not authorization.lower().startswith("bearer "):
        raise _unauthorized("Sign in required")
    token = authorization.split(" ", 1)[1].strip()

    try:
        signing_key = _jwks_client.get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            issuer=ISSUER,
            options={"require": ["exp", "iss", "token_use", "client_id"]},
        )
    except jwt.ExpiredSignatureError:
        raise _unauthorized("Session expired, please sign in again")
    except Exception:
        raise _unauthorized("Invalid token")

    # Cognito access tokens carry the app client in `client_id` (they have no `aud`)
    if claims.get("token_use") != "access" or claims.get("client_id") != APP_CLIENT_ID:
        raise _unauthorized("Invalid token")

    return claims
