"""Live mode over /ws/voice: streamed microphone audio, server-side turn detection."""

import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from tests.fakes import FakeProviderClient, HashingEmbedder
from voice_agent.pipeline import VoiceAgent
from voice_agent.rag_pipeline import RAGPipeline
from voice_agent.server import create_app, security
from voice_agent.server.deps import Services
from voice_agent.server.routes import voice_ws
from voice_agent.vector_store import VectorStore


@pytest.fixture
def provider():
    return FakeProviderClient()


@pytest.fixture
def client(tmp_path, provider):
    store = VectorStore(persist_dir=str(tmp_path / "chroma"), embedding_function=HashingEmbedder())
    store.add_documents([Document(page_content="Our office is open nine to five.", metadata={"source": "faq.txt"})])
    agent = VoiceAgent(rag_pipeline=RAGPipeline(vector_store=store, sarvam_client=provider), sarvam_client=provider)
    security.limiter.reset()
    with TestClient(create_app(Services(vector_store=store, agent=agent))) as test_client:
        yield test_client


def _until(ws, *terminal):
    events = []
    while True:
        events.append(ws.receive_json())
        if events[-1]["type"] in terminal:
            return events


class LoudnessVAD:
    """Deterministic stand-in for Silero: any non-zero frame is speech."""

    name = "test"

    def reset(self):
        pass

    def __call__(self, frame):
        return 0.95 if np.abs(frame).max() > 0.01 else 0.0


def speech(ms):
    n = ms * 16
    return (np.sin(np.arange(n) / 3) * 8000).astype("<i2").tobytes()


def quiet(ms):
    return b"\x00\x00" * (ms * 16)


def stream(ws, pcm, chunk=2048):
    for i in range(0, len(pcm), chunk):
        ws.send_bytes(pcm[i:i + chunk])


@pytest.fixture
def heard(provider, monkeypatch):
    """Use the loudness detector and record what speech-to-text receives."""
    monkeypatch.setattr(voice_ws, "create_vad", lambda backend: LoudnessVAD())
    monkeypatch.setattr(voice_ws, "_BURST_SECONDS", 60.0)
    calls = []
    original = provider.transcribe

    async def transcribe(audio_bytes, language_code="unknown", audio_format="webm"):
        calls.append({"audio": audio_bytes, "format": audio_format, "language": language_code})
        return await original(audio_bytes, language_code, audio_format)

    provider.transcribe = transcribe
    return calls


def seconds_of(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as wav:
        return wav.getnframes() / wav.getframerate()


def test_a_pause_ends_the_turn_and_the_agent_answers(client, provider, heard):
    provider.transcript = "What are your office hours?"
    with client.websocket_connect("/ws/voice") as ws:
        ws.send_json({"type": "live_start", "language": "en-IN", "end_of_turn_ms": 600})
        assert ws.receive_json() == {"type": "live_ready", "vad": "test", "end_of_turn_ms": 608}

        stream(ws, quiet(300) + speech(1200) + quiet(800))
        events = _until(ws, "done", "noise", "error")
        kinds = [e["type"] for e in events]
        assert kinds[:4] == ["speech_started", "speech_stopped", "processing", "transcript"]
        assert kinds[-1] == "done" and events[-1]["answer"] == provider.answer
        assert events[1]["speech_ms"] >= 1100

    assert len(heard) == 1 and heard[0]["format"] == "wav" and heard[0]["language"] == "en-IN"
    # Lead-in + words + a short tail: not the 800 ms pause, not the 300 ms before.
    assert 1.2 <= seconds_of(heard[0]["audio"]) <= 1.8


def test_carrying_on_after_a_pause_sends_one_question(client, provider, heard):
    provider.transcript = "What are your office hours on Sunday?"
    provider.tts_delays = {"Our office is open nine to five.": 2.0}      # the first reply is slow
    with client.websocket_connect("/ws/voice") as ws:
        ws.send_json({"type": "live_start", "end_of_turn_ms": 600})
        ws.receive_json()

        stream(ws, speech(800) + quiet(700))
        _until(ws, "transcript")                     # the reply to the first half is under way
        stream(ws, speech(600))
        started = _until(ws, "speech_started")[-1]
        assert started == {"type": "speech_started", "interrupted": True, "merged": True}

        provider.tts_delays = {}
        stream(ws, quiet(700))
        events = _until(ws, "done", "noise", "error")
        assert [e["type"] for e in events].count("done") == 1          # the first reply never finished

    assert len(heard) == 2
    first, merged = (seconds_of(call["audio"]) for call in heard)
    assert merged > first + 0.6                       # both halves, in one recording


def test_talking_over_a_finished_reply_is_a_new_question(client, provider, heard):
    provider.transcript = "What are your office hours?"
    with client.websocket_connect("/ws/voice") as ws:
        ws.send_json({"type": "live_start", "end_of_turn_ms": 600})
        ws.receive_json()
        stream(ws, speech(600) + quiet(700))
        assert _until(ws, "done", "noise", "error")[-1]["type"] == "done"

        ws.send_json({"type": "playback", "playing": True})            # the answer is being heard
        stream(ws, speech(600))
        assert _until(ws, "speech_started")[-1] == {"type": "speech_started", "interrupted": True, "merged": False}
        stream(ws, quiet(700))
        assert _until(ws, "done", "noise", "error")[-1]["type"] == "done"

    assert len(heard) == 2 and seconds_of(heard[1]["audio"]) < 1.2


def test_with_barge_in_off_the_agent_is_not_interrupted(client, provider, heard):
    with client.websocket_connect("/ws/voice") as ws:
        ws.send_json({"type": "live_start", "barge_in": False})
        ws.receive_json()
        ws.send_json({"type": "playback", "playing": True})
        stream(ws, speech(800) + quiet(800))
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"                     # nothing else was sent
    assert heard == []


def test_a_cough_is_discarded(client, provider, heard, monkeypatch):
    with client.websocket_connect("/ws/voice") as ws:
        ws.send_json({"type": "live_start", "end_of_turn_ms": 600})
        ws.receive_json()
        stream(ws, speech(170) + quiet(800))
        assert [e["type"] for e in _until(ws, "speech_discarded")] == ["speech_started", "speech_discarded"]
    assert heard == []


def test_settings_change_mid_call_and_stop_ends_listening(client, provider, heard):
    provider.transcript = "What are your office hours?"
    with client.websocket_connect("/ws/voice") as ws:
        ws.send_json({"type": "live_start", "end_of_turn_ms": 600})
        ws.receive_json()
        ws.send_json({"type": "live_config", "end_of_turn_ms": 1500, "language": "hi-IN"})
        stream(ws, speech(600) + quiet(900))                           # shorter than the new pause
        ws.send_json({"type": "ping"})
        assert [e["type"] for e in _until(ws, "pong")] == ["speech_started", "pong"]
        stream(ws, quiet(700))
        assert _until(ws, "speech_stopped")
        assert _until(ws, "done", "noise", "error")[-1]["type"] == "done"
        assert heard[0]["language"] == "hi-IN"

        ws.send_json({"type": "live_stop"})
        stream(ws, speech(600) + quiet(2000))
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
    assert len(heard) == 1


def test_audio_outside_a_live_call_or_malformed_is_ignored(client, provider, heard):
    with client.websocket_connect("/ws/voice") as ws:
        stream(ws, speech(600) + quiet(800))                           # before live_start
        ws.send_json({"type": "live_start", "end_of_turn_ms": 9999, "language": "../etc", "barge_in": "no"})
        ready = ws.receive_json()
        assert ready["end_of_turn_ms"] == 3008                         # clamped to 3 s (whole frames)
        ws.send_bytes(b"\x01\x02\x03")                                 # odd length: not 16-bit PCM
        ws.send_bytes(b"\x00" * (voice_ws._MAX_FRAME_BYTES + 2))       # oversized
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
    assert heard == []


def test_audio_faster_than_real_time_is_dropped(client, provider, heard, monkeypatch):
    monkeypatch.setattr(voice_ws, "_BURST_SECONDS", 1.0)
    with client.websocket_connect("/ws/voice") as ws:
        ws.send_json({"type": "live_start", "end_of_turn_ms": 600})
        ws.receive_json()
        stream(ws, quiet(1200) + speech(600) + quiet(800))             # 2.6 s sent at once
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"                     # the speech never got through
    assert heard == []
