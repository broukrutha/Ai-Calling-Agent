"""Public, stateless practice surface. No admin APIs, real calendars or telephone access."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from voice_agent.booking import BookingSession, calcom, handle_booking_query, store

router = APIRouter()
WEB = Path(__file__).resolve().parents[1] / "demo"


@router.get("/")
def home():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


@router.get("/speech.js")
def speech():
    return FileResponse(WEB / "speech.js", media_type="application/javascript")


@router.get("/health")
def health():
    return {"mode": "practice", "mock_calendar": calcom.is_mock_mode(), "telephony": False}


class Turns(BaseModel):
    messages: list[str] = Field(min_length=1, max_length=12)


@router.post("/practice")
async def practice(body: Turns):
    if not calcom.is_mock_mode():
        raise HTTPException(503, "Practice requires a mock calendar.")
    if any(not msg.strip() or len(msg) > 240 for msg in body.messages):
        raise HTTPException(422, "Use a short message.")
    session = BookingSession()
    with store.practice_calendar():
        for index, msg in enumerate(body.messages):
            result = await handle_booking_query(msg, session, "Demo Guest", "guest@example.com")
            if result.completed:
                if index != len(body.messages) - 1:
                    raise HTTPException(409, "Start a new session.")
                return {"reply": "Practice booking confirmed. No email or calendar invite was sent.",
                        "complete": True, "reference": result.ref_code}
        return {"reply": result.text, "complete": False, "stage": session.state.value}
