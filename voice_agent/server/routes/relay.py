"""Narrow service-to-service transcription. No booking or telephone privileges."""

import hmac
import os
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from voice_agent import config
from voice_agent.sarvam_client import SarvamClient
from voice_agent.server.security import rate_limit

router = APIRouter(prefix="/relay")
MAX_AUDIO = 1_000_000


def authorized(request: Request) -> None:
    secret = os.environ.get("RELAY_VOICE_TOKEN", "")
    if len(secret) < 32 or not hmac.compare_digest(
        request.headers.get("authorization", "").encode(), ("Bearer " + secret).encode()
    ):
        raise HTTPException(403, "Voice integration disabled or unauthorized.")
    if not config.SARVAM_API_KEY:
        raise HTTPException(503, "Speech provider not configured.")


@router.post("/transcribe", dependencies=[Depends(authorized), Depends(rate_limit("expensive"))])
async def transcribe(request: Request, language: Literal["en-IN", "hi-IN", "ta-IN"]):
    if request.headers.get("content-type", "").split(";")[0] != "audio/webm":
        raise HTTPException(415)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_AUDIO:
            raise HTTPException(413)
        data.extend(chunk)
    if not data:
        raise HTTPException(422)
    client = SarvamClient()
    try:
        result = await client.transcribe(bytes(data), language_code=language, audio_format="webm")
        return JSONResponse({"text": result.transcript}, headers={"Cache-Control": "no-store"})
    finally:
        await client.close()
