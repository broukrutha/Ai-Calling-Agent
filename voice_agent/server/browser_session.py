"""Admin sign-in for the console. The browser never needs to persist an API key."""

import hashlib
import secrets

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from itsdangerous import BadData, URLSafeTimedSerializer

from voice_agent import config
from voice_agent.server import security

router = APIRouter(prefix="/admin/session")
_LIFETIME = 30 * 86400


def _cookie():
    return "__Host-voice-admin" if config.IS_PRODUCTION else "voice-admin-dev"


def _signer():
    return URLSafeTimedSerializer(
        config.ADMIN_API_TOKEN, salt="voice-admin-session-v1", signer_kwargs={"digest_method": hashlib.sha256}
    )


def _same_site(request: Request) -> bool:
    if request.headers.get("x-voice-console") != "1":
        return False
    if request.headers.get("sec-fetch-site", "same-origin") != "same-origin":
        return False
    scheme = "https" if config.IS_PRODUCTION else request.url.scheme
    origin = request.headers.get("origin")
    return origin is None or origin == f"{scheme}://{request.headers.get('host')}"


def signed_in(request: Request) -> bool:
    value = request.cookies.get(_cookie())
    if not config.ADMIN_API_TOKEN or not value or not _same_site(request):
        return False
    try:
        return bool(_signer().loads(value, max_age=_LIFETIME))
    except BadData:
        return False


@router.get("")
async def status(request: Request):
    return {"signed_in": signed_in(request)}


@router.post("", dependencies=[Depends(security.rate_limit("expensive"))])
async def login(request: Request, response: Response):
    if not _same_site(request):
        raise HTTPException(403, "Open Settings on the console itself.")
    if not config.ADMIN_API_TOKEN or not security.token_is_valid(request.headers.get("x-admin-token", "")):
        raise HTTPException(401, "Invalid admin token.")
    response.set_cookie(
        _cookie(), _signer().dumps(secrets.token_urlsafe(24)), max_age=_LIFETIME,
        secure=config.IS_PRODUCTION or request.url.scheme == "https", httponly=True, samesite="strict", path="/",
    )
    return {"signed_in": True}


@router.delete("")
async def logout(request: Request, response: Response):
    if not _same_site(request):
        raise HTTPException(403, "Open Settings on the console itself.")
    response.delete_cookie(
        _cookie(), path="/", secure=config.IS_PRODUCTION or request.url.scheme == "https",
        httponly=True, samesite="strict",
    )
    return {"signed_in": False}
