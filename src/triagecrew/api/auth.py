"""JWT login with roles. The person acting is the token subject, never a name typed into a form."""

import os
import time
from dataclasses import dataclass

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

# each role can do everything the ones before it can; "uploader" is whoever signs in without having been given a role
ROLES = ("viewer", "uploader", "analyst", "approver", "admin")
ALGORITHM = "HS256"
_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class User:
    sub: str
    role: str


def check_key(key: str | None) -> str:
    if not key or len(key.encode()) < 32:
        raise ValueError("TRIAGECREW_JWT_KEY must be set and at least 32 bytes")
    return key


def issue_token(sub: str, role: str, ttl_minutes: int, key: str) -> str:
    if role not in ROLES or not sub.strip():
        raise ValueError(f"bad subject or role {role!r}")
    now = int(time.time())
    return jwt.encode({"sub": sub.strip().casefold(), "role": role, "iat": now, "exp": now + 60 * ttl_minutes},
                      check_key(key), ALGORITHM)


def require(role: str):
    """FastAPI dependency: 401 for a missing/invalid/expired token, 403 for a role below `role`."""
    needed = ROLES.index(role)

    def dep(cred: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> User:
        if cred is None:
            raise HTTPException(401, "missing token")
        try:
            claims = jwt.decode(cred.credentials, check_key(os.environ.get("TRIAGECREW_JWT_KEY")),
                                algorithms=[ALGORITHM], options={"require": ["exp", "sub"]})
        except jwt.PyJWTError:
            raise HTTPException(401, "invalid token") from None
        if claims.get("role") not in ROLES or not str(claims["sub"]).strip():
            raise HTTPException(401, "invalid token")
        if ROLES.index(claims["role"]) < needed:
            raise HTTPException(403, f"needs role {role}")
        return User(str(claims["sub"]), claims["role"])

    return dep
