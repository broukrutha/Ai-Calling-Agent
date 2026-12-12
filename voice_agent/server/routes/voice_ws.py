"""
``/ws/voice`` — the real-time channel used by the web client.

Client → server
    {"type": "ping"}
    {"type": "query", "query": "...", "language": "en-IN"}
    {"type": "audio", "data": "<base64>", "format": "webm", "language": "unknown", "duration_ms": 2300}
    {"type": "cancel"}                                      stop the turn in progress (barge-in)

  Live mode: the browser streams the microphone and the server decides when
  the caller has finished speaking (voice_agent/turn_detection.py).
    {"type": "live_start", "language": "unknown", "barge_in": true, "end_of_turn_ms": 700}
    <binary messages>                                       16 kHz mono 16-bit little-endian PCM
    {"type": "live_config", ...}                            same fields as live_start, mid-call
    {"type": "playback", "playing": true}                   the agent's voice is (not) audible
    {"type": "live_stop"}

Server → client
    {"type": "pong", "ready": true}
    {"type": "live_ready", "vad": "silero", "end_of_turn_ms": 700}
    {"type": "speech_started", "interrupted": false, "merged": false}
    {"type": "speech_stopped", "speech_ms": 1830}           end of turn: a reply is on its way
    {"type": "speech_discarded"}                            too short to be words
    {"type": "processing"}                                  a new turn has started
    {"type": "transcript",  "text": "..."}
    {"type": "noise",       "message": "..."}
    {"type": "text_chunk",  "text": "..."}
    {"type": "audio_chunk", "audio": "<base64 wav>"}        one per sentence, in order
    {"type": "done",        "answer": ..., "latency": {...}, "cost_inr": ..., ...}
    {"type": "text_result", ...}                            reply to "query"
    {"type": "error",       "message": "..."}

Each connection has its own conversation memory and booking state.

Turns run in a task beside the receive loop, so the caller can interrupt: a
``cancel`` message, a new utterance, or (live mode) the caller starting to
speak stops the current turn at once instead of paying for the rest of an
answer nobody will hear.

A pause in the middle of a sentence ends a live turn too early. If the caller
carries on within ``LIVE_MERGE_WINDOW_MS`` while the reply is still being
prepared, that reply is dropped (``merged: true``) and both parts are sent to
speech-to-text as one recording, so the question is answered whole.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from voice_agent import config
from voice_agent.logging_config import request_id_var
from voice_agent.pipeline import ConversationSession
from voice_agent.sarvam_client import LLMUnavailableError, ProviderError
from voice_agent.server.deps import AgentUnavailableError, get_services_ws
from voice_agent.server.security import allow, websocket_origin_allowed
from voice_agent.turn_detection import (
    SAMPLE_RATE,
    SpeechEnded,
    SpeechStarted,
    TurnDetector,
    create_vad,
    pcm_to_wav,
    silence,
)

logger = logging.getLogger(__name__)
router = APIRouter()

_LANGUAGE_RE = re.compile(r"^(unknown|[a-z]{2,3}-IN)$")
_FORMAT_RE = re.compile(r"^[a-z0-9/;=. -]{1,60}$")
# Base64 inflates by 4/3; allow a little room for the JSON envelope.
_MAX_MESSAGE_CHARS = config.MAX_AUDIO_BYTES * 4 // 3 + 4096

_BYTES_PER_SECOND = SAMPLE_RATE * 2
_MAX_FRAME_BYTES = 64 * 1024                 # 2 s of audio; browsers send ~64 ms at a time
# Live audio may arrive a little faster than real time (network jitter) but not
# much: anything beyond this budget is dropped so a client can't burn CPU.
_REALTIME_ALLOWANCE = 1.25
_BURST_SECONDS = 3.0
_MERGE_GAP = silence(200)                    # between the two parts of a merged question
_MAX_MERGED_BYTES = 25 * _BYTES_PER_SECOND


@dataclass
class _Live:
    detector: TurnDetector
    language: str
    started: float
    received: int = 0
    last_audio: bytes = b""      # PCM of the latest turn, kept in case the caller carries on
    last_ended: float = 0.0
    carry: bytes = b""           # an earlier part of the question, to go in front of the next


class _Connection:
    def __init__(self, websocket: WebSocket, services) -> None:
        self.websocket = websocket
        self.services = services
        self.session = ConversationSession()
        self.current: asyncio.Task | None = None
        self.live: _Live | None = None
        self._send_lock = asyncio.Lock()

    async def send(self, **payload) -> None:
        # Turns and the receive loop both send; one message at a time on the wire.
        async with self._send_lock:
            await self.websocket.send_text(json.dumps(payload, ensure_ascii=False))

    async def error(self, message: str) -> None:
        await self.send(type="error", message=message)

    async def safe_error(self, message: str) -> None:
        with contextlib.suppress(Exception):
            await self.error(message)

    @property
    def turn_running(self) -> bool:
        return self.current is not None and not self.current.done()

    async def stop_current(self) -> None:
        if self.turn_running:
            self.current.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.current
        self.current = None

    async def begin_turn(self, kind: str, message: dict) -> None:
        if allow(self.websocket, "expensive"):
            await self.error("You're sending requests too quickly. Please wait a moment.")
            return
        await self.stop_current()          # a new turn interrupts the previous one
        self.current = asyncio.create_task(_run_turn(self, kind, message))

    # ── Live mode ────────────────────────────────────────────────────────────

    async def start_live(self, message: dict) -> None:
        settings = _live_settings(message, {})
        vad = create_vad(config.VAD_BACKEND)
        detector = TurnDetector(vad, end_of_turn_ms=settings["end_of_turn_ms"], barge_in=settings["barge_in"])
        self.live = _Live(detector=detector, language=settings["language"], started=time.monotonic())
        logger.info("Live mode on (%s VAD, %d ms pause)", vad.name, detector.end_of_turn_ms)
        await self.send(type="live_ready", vad=vad.name, end_of_turn_ms=detector.end_of_turn_ms)

    def configure_live(self, message: dict) -> None:
        live = self.live
        if live is None:
            return
        current = {
            "language": live.language,
            "barge_in": live.detector.barge_in,
            "end_of_turn_ms": live.detector.end_of_turn_ms,
        }
        settings = _live_settings(message, current)
        live.language = settings["language"]
        live.detector.barge_in = settings["barge_in"]
        live.detector.end_of_turn_ms = settings["end_of_turn_ms"]

    async def on_audio(self, data: bytes) -> None:
        live = self.live
        if live is None or not data or len(data) > _MAX_FRAME_BYTES or len(data) % 2:
            return
        budget = ((time.monotonic() - live.started) * _REALTIME_ALLOWANCE + _BURST_SECONDS) * _BYTES_PER_SECOND
        if live.received + len(data) > budget:
            return
        live.received += len(data)
        for event in live.detector.push(data):
            if isinstance(event, SpeechStarted):
                await self._speech_started(live)
            elif isinstance(event, SpeechEnded):
                await self._speech_ended(live, event)
            else:
                await self._speech_discarded(live)

    async def _speech_started(self, live: _Live) -> None:
        running = self.turn_running
        merged = (
            running
            and bool(live.last_audio)
            and not live.carry
            and time.monotonic() - live.last_ended <= config.LIVE_MERGE_WINDOW_MS / 1000
            and len(live.last_audio) < _MAX_MERGED_BYTES
        )
        if merged:
            live.carry = live.last_audio
        interrupted = running or live.detector.playing
        await self.stop_current()
        await self.send(type="speech_started", interrupted=interrupted, merged=merged)

    async def _speech_ended(self, live: _Live, event: SpeechEnded) -> None:
        audio = event.audio
        if live.carry:
            audio = live.carry + _MERGE_GAP + audio
            live.carry = b""
        live.last_audio = audio
        live.last_ended = time.monotonic()
        await self.send(type="speech_stopped", speech_ms=event.speech_ms)
        await self.begin_turn("pcm", {"pcm": audio, "language": live.language})

    async def _speech_discarded(self, live: _Live) -> None:
        if live.carry:
            # A cough cancelled a reply that was still wanted: ask again.
            audio, live.carry = live.carry, b""
            live.last_ended = time.monotonic()
            await self.begin_turn("pcm", {"pcm": audio, "language": live.language})
        else:
            await self.send(type="speech_discarded")


def _live_settings(message: dict, current: dict) -> dict:
    language = message.get("language", current.get("language", "unknown"))
    if not isinstance(language, str) or not _LANGUAGE_RE.match(language):
        language = current.get("language", "unknown")
    barge_in = message.get("barge_in", current.get("barge_in", True))
    end_of_turn = message.get("end_of_turn_ms", current.get("end_of_turn_ms", config.LIVE_END_OF_TURN_MS))
    if not isinstance(end_of_turn, (int, float)) or isinstance(end_of_turn, bool):
        end_of_turn = config.LIVE_END_OF_TURN_MS
    return {
        "language": language,
        "barge_in": barge_in is not False,
        "end_of_turn_ms": int(min(max(end_of_turn, 300), 3000)),
    }


@router.websocket("/ws/voice")
async def voice_websocket(websocket: WebSocket) -> None:
    if not websocket_origin_allowed(websocket):
        logger.warning("WebSocket refused: origin %r is not allowed", websocket.headers.get("origin"))
        await websocket.close(code=1008, reason="Origin not allowed")
        return

    await websocket.accept()
    request_id_var.set(f"ws-{uuid.uuid4().hex[:8]}")
    conn = _Connection(websocket, get_services_ws(websocket))
    logger.info("WebSocket connected")

    try:
        while True:
            incoming = await websocket.receive()
            if incoming["type"] == "websocket.disconnect":
                break
            data = incoming.get("bytes")
            if data is not None:
                await conn.on_audio(data)
                continue

            raw = incoming.get("text") or ""
            if len(raw) > _MAX_MESSAGE_CHARS:
                await conn.error("That recording is too long. Please keep it under a minute.")
                continue
            try:
                message = json.loads(raw)
                kind = message.get("type") if isinstance(message, dict) else None
            except ValueError:
                kind = None
            if kind is None:
                await conn.error("Malformed message.")
                continue

            if kind == "ping":
                await conn.send(type="pong", ready=conn.services.agent_ready)
            elif kind == "cancel":
                await conn.stop_current()
            elif kind == "live_start":
                await conn.start_live(message)
            elif kind == "live_config":
                conn.configure_live(message)
            elif kind == "live_stop":
                conn.live = None
            elif kind == "playback":
                if conn.live is not None:
                    conn.live.detector.playing = message.get("playing") is True
            elif kind in ("query", "audio"):
                await conn.begin_turn(kind, message)
            else:
                await conn.error("Unknown message type.")

    except WebSocketDisconnect:
        pass
    finally:
        logger.info("WebSocket disconnected")
        await conn.stop_current()


async def _run_turn(conn: _Connection, kind: str, message: dict) -> None:
    try:
        agent = conn.services.agent
        if kind == "query":
            await _handle_query(conn, agent, message)
        elif kind == "pcm":
            pcm = message["pcm"]
            await _stream_voice_turn(
                conn, agent, pcm_to_wav(pcm), audio_format="wav",
                language=message["language"], seconds=len(pcm) / _BYTES_PER_SECOND,
            )
        else:
            await _handle_audio(conn, agent, message)
    except asyncio.CancelledError:
        raise
    except AgentUnavailableError as exc:
        await conn.safe_error(str(exc))
    except LLMUnavailableError:
        logger.exception("LLM unavailable")
        await conn.safe_error("The assistant is temporarily unavailable. Please try again shortly.")
    except ProviderError:
        logger.exception("Speech provider error")
        await conn.safe_error("The speech service is temporarily unavailable. Please try again shortly.")
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Unhandled error in voice WebSocket")
        await conn.safe_error("Something went wrong on our side. Please try again.")


async def _handle_query(conn: _Connection, agent, message: dict) -> None:
    query = str(message.get("query") or "").strip()
    if not query:
        await conn.error("Please type a question.")
        return
    if len(query) > config.MAX_QUERY_CHARS:
        await conn.error(f"Questions are limited to {config.MAX_QUERY_CHARS} characters.")
        return
    language = str(message.get("language") or "en-IN")
    await conn.send(type="processing")
    result = await agent.query_text(
        query, session=conn.session, language=language if _LANGUAGE_RE.match(language) else "en-IN"
    )
    await conn.send(type="text_result", **result)


async def _handle_audio(conn: _Connection, agent, message: dict) -> None:
    try:
        audio = base64.b64decode(str(message.get("data") or ""), validate=True)
    except (binascii.Error, ValueError):
        await conn.error("The recording could not be decoded.")
        return
    if not audio:
        await conn.error("The recording was empty.")
        return
    if len(audio) > config.MAX_AUDIO_BYTES:
        await conn.error("That recording is too long. Please keep it under a minute.")
        return

    language = str(message.get("language") or "unknown")
    audio_format = str(message.get("format") or "webm").lower()
    duration_ms = message.get("duration_ms")
    seconds = duration_ms / 1000 if isinstance(duration_ms, (int, float)) and 0 < duration_ms < 600_000 else None
    await _stream_voice_turn(
        conn, agent, audio,
        audio_format=audio_format if _FORMAT_RE.match(audio_format) else "webm",
        language=language, seconds=seconds,
    )


async def _stream_voice_turn(
    conn: _Connection, agent, audio: bytes, *, audio_format: str, language: str, seconds: float | None
) -> None:
    await conn.send(type="processing")
    async for event in agent.run_stream(
        audio_bytes=audio,
        language_code=language if _LANGUAGE_RE.match(language) else "unknown",
        audio_format=audio_format,
        session=conn.session,
        audio_seconds=seconds,
    ):
        if event["type"] == "audio_chunk":
            event = {**event, "audio": base64.b64encode(event["audio"]).decode()}
        await conn.send(**event)
