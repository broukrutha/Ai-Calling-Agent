"""
Turn detection for live conversations: from a stream of 16 kHz audio, decide
when the caller starts talking and when they have finished.

Each 32 ms frame gets a speech probability from Silero VAD, a 1.2 MB neural
voice-activity model run with ONNX Runtime (about 0.1 ms a frame on one CPU
core). If the model can't be loaded, an energy detector that tracks the
background noise level stands in. ``TurnDetector`` turns the probabilities
into events:

    SpeechStarted    speech confirmed; used to interrupt the agent (barge-in)
    SpeechEnded      the caller paused long enough; carries the utterance
    SpeechDiscarded  too short to be words (a cough, a click, a bump)

This is the same design the LiveKit and Pipecat voice frameworks use: the
server hears a continuous stream, so the end of a turn costs no upload time
and the recording sent to speech-to-text holds only the words plus a short
pad, not the silence around them.
"""

from __future__ import annotations

import io
import logging
import math
import threading
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512                       # the window Silero VAD is trained on at 16 kHz
FRAME_BYTES = FRAME_SAMPLES * 2           # 16-bit PCM
FRAME_MS = FRAME_SAMPLES * 1000 // SAMPLE_RATE

MODEL_PATH = Path(__file__).parent / "models" / "silero_vad_16k.onnx"
_CONTEXT_SAMPLES = 64                     # samples of the previous frame the model expects in front


# ── Voice activity detectors ─────────────────────────────────────────────────

class _SileroModel:
    """One ONNX Runtime session for the process. Streams keep their own state."""

    _session = None
    _error = ""
    _lock = threading.Lock()

    @classmethod
    def session(cls):
        if cls._session is None and not cls._error:
            with cls._lock:
                if cls._session is None and not cls._error:
                    try:
                        import onnxruntime as ort

                        options = ort.SessionOptions()
                        options.intra_op_num_threads = 1
                        options.inter_op_num_threads = 1
                        options.log_severity_level = 3
                        cls._session = ort.InferenceSession(
                            str(MODEL_PATH), sess_options=options, providers=["CPUExecutionProvider"]
                        )
                    except Exception as exc:     # missing file, broken install: fall back, don't fail
                        cls._error = f"{type(exc).__name__}: {exc}"[:300]
                        logger.warning("Silero VAD unavailable, using the energy detector: %s", cls._error)
        return cls._session

    @classmethod
    def error(cls) -> str:
        return cls._error


class SileroVAD:
    """Speech probability per frame from Silero VAD (MIT licence, models/SILERO-LICENSE.txt)."""

    name = "silero"
    _SR = np.array(SAMPLE_RATE, dtype=np.int64)

    def __init__(self, session) -> None:
        self._session = session
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT_SAMPLES), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        window = np.concatenate((self._context, frame[np.newaxis, :]), axis=1)
        out, self._state = self._session.run(None, {"input": window, "state": self._state, "sr": self._SR})
        self._context = window[:, -_CONTEXT_SAMPLES:]
        return float(out[0][0])


class EnergyVAD:
    """
    Fallback detector: loudness above the background noise level, mapped to a
    probability. Handles steady noise (fans, hum); a neural model is far
    better with clicks, music and other voices.
    """

    name = "energy"
    _WARMUP_FRAMES = 10

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.noise_db = -60.0
        self._seen = 0

    def __call__(self, frame: np.ndarray) -> float:
        level = float(np.sqrt(np.mean(frame * frame))) + 1e-9
        db = 20 * math.log10(level)
        self._seen += 1
        if self._seen <= self._WARMUP_FRAMES:
            # Start from what the room sounds like, assuming nobody speaks in the first 0.3 s.
            self.noise_db += (db - self.noise_db) / self._seen
        elif db < self.noise_db:
            self.noise_db += (db - self.noise_db) * 0.2      # quiet: follow quickly
        else:
            self.noise_db += (db - self.noise_db) * 0.004    # loud: speech must not raise the floor
        if db < -55:
            return 0.0                                       # near-silence is never speech
        snr = db - max(self.noise_db, -70.0)
        return 1.0 / (1.0 + math.exp(-(snr - 10.0) / 2.5))


def create_vad(backend: str = "auto"):
    """A fresh detector for one stream: Silero unless it is unavailable or ``backend`` is "energy"."""
    if backend != "energy":
        session = _SileroModel.session()
        if session is not None:
            return SileroVAD(session)
    return EnergyVAD()


def vad_status(backend: str = "auto") -> dict:
    """For /health: which detector live conversations use, and why not Silero if it isn't."""
    if backend == "energy":
        return {"backend": "energy", "reason": "VAD_BACKEND=energy"}
    if _SileroModel.session() is not None:
        return {"backend": "silero"}
    return {"backend": "energy", "reason": _SileroModel.error()}


# ── Turn detector ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SpeechStarted:
    pass


@dataclass(frozen=True)
class SpeechEnded:
    audio: bytes          # 16 kHz mono 16-bit PCM: short lead-in, the words, a short tail
    speech_ms: int
    forced: bool = False  # cut at the length limit rather than by a pause


@dataclass(frozen=True)
class SpeechDiscarded:
    pass


class TurnDetector:
    """
    Feed it PCM in any chunk size with ``push``; it returns the events those
    bytes completed.

    Speech starts after ``min_speech_ms`` of frames that score above the start
    threshold, and ends after ``end_of_turn_ms`` below the (lower) end
    threshold: the gap between the two thresholds stops a word that trails
    off from ending a turn early. While the agent's own voice is playing
    (``playing``), starting needs a higher score held for longer, so a cough
    or the echo of the agent is less likely to interrupt it; with
    ``barge_in`` off nothing said during playback starts a turn.
    """

    START_THRESHOLD = 0.5
    END_THRESHOLD = 0.35
    BARGE_IN_THRESHOLD = 0.6

    def __init__(
        self,
        vad,
        *,
        end_of_turn_ms: int = 700,
        min_speech_ms: int = 160,
        barge_in_speech_ms: int = 256,
        pre_roll_ms: int = 320,
        tail_ms: int = 192,
        min_utterance_ms: int = 200,
        max_utterance_ms: int = 30_000,
        barge_in: bool = True,
    ) -> None:
        self.vad = vad
        self.barge_in = barge_in
        self.playing = False
        self.min_utterance_ms = min_utterance_ms
        self._start_frames = _frames(min_speech_ms)
        self._barge_frames = _frames(barge_in_speech_ms)
        self._pre_roll_frames = _frames(pre_roll_ms)
        self._tail_frames = _frames(tail_ms)
        self._max_frames = _frames(max_utterance_ms)
        self.end_of_turn_ms = end_of_turn_ms
        self._recent: deque[bytes] = deque(
            maxlen=self._pre_roll_frames + max(self._start_frames, self._barge_frames)
        )
        self._pending = bytearray()
        self.reset()

    @property
    def end_of_turn_ms(self) -> int:
        return self._end_frames * FRAME_MS

    @end_of_turn_ms.setter
    def end_of_turn_ms(self, value: int) -> None:
        self._end_frames = _frames(value)

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def reset(self) -> None:
        """Forget everything heard so far (used when listening stops and starts again)."""
        self.vad.reset()
        self._pending.clear()
        self._recent.clear()
        self._in_speech = False
        self._frames: list[bytes] = []
        self._run = 0
        self._silence = 0
        self._speech_frames = 0

    def push(self, pcm: bytes) -> list[SpeechStarted | SpeechEnded | SpeechDiscarded]:
        self._pending += pcm
        events = []
        while len(self._pending) >= FRAME_BYTES:
            frame = bytes(self._pending[:FRAME_BYTES])
            del self._pending[:FRAME_BYTES]
            samples = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
            probability = self.vad(samples)
            event = self._speaking(frame, probability) if self._in_speech else self._idle(frame, probability)
            if event is not None:
                events.append(event)
        return events

    def _idle(self, frame: bytes, probability: float):
        self._recent.append(frame)
        guarded = self.playing
        if guarded and not self.barge_in:
            self._run = 0
            return None
        threshold = self.BARGE_IN_THRESHOLD if guarded else self.START_THRESHOLD
        if probability >= threshold:
            self._run += 1
        elif probability < self.END_THRESHOLD:
            self._run = 0
        if self._run < (self._barge_frames if guarded else self._start_frames):
            return None
        # Confirmed. The utterance begins a little before the first speech frame,
        # so a soft first consonant is not clipped.
        keep = min(len(self._recent), self._pre_roll_frames + self._run)
        self._frames = list(self._recent)[-keep:]
        self._recent.clear()
        self._in_speech = True
        self._speech_frames = self._run
        self._silence = 0
        self._run = 0
        return SpeechStarted()

    def _speaking(self, frame: bytes, probability: float):
        self._frames.append(frame)
        if probability < self.END_THRESHOLD:
            self._silence += 1
        else:
            self._silence = 0
            self._speech_frames += 1
        forced = len(self._frames) >= self._max_frames
        if self._silence < self._end_frames and not forced:
            return None

        frames = self._frames
        excess = self._silence - self._tail_frames
        if excess > 0:
            frames = frames[:-excess]          # keep only a short tail of the closing pause
        speech_ms = self._speech_frames * FRAME_MS
        self._in_speech = False
        self._frames = []
        self._silence = 0
        self._speech_frames = 0
        if speech_ms < self.min_utterance_ms:
            return SpeechDiscarded()
        return SpeechEnded(audio=b"".join(frames), speech_ms=speech_ms, forced=forced)


def _frames(ms: int) -> int:
    return max(1, round(ms / FRAME_MS))


def pcm_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Wrap 16-bit mono PCM in a WAV header (what speech-to-text accepts)."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm)
    return buffer.getvalue()


def silence(ms: int, sample_rate: int = SAMPLE_RATE) -> bytes:
    return b"\x00\x00" * (sample_rate * ms // 1000)
