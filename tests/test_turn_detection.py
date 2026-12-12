"""Turn detection: when a live caller starts, pauses and finishes speaking."""

import io
import wave

import numpy as np
import pytest

from voice_agent import turn_detection
from voice_agent.turn_detection import (
    FRAME_BYTES,
    FRAME_MS,
    EnergyVAD,
    SileroVAD,
    SpeechDiscarded,
    SpeechEnded,
    SpeechStarted,
    TurnDetector,
    create_vad,
    pcm_to_wav,
    vad_status,
)


class ScriptedVAD:
    """Returns the next probability from a list (then silence)."""

    def __init__(self, probabilities):
        self.probabilities = list(probabilities)
        self.calls = 0

    def reset(self):
        pass

    def __call__(self, frame):
        value = self.probabilities[self.calls] if self.calls < len(self.probabilities) else 0.0
        self.calls += 1
        return value


def frames(n, value=0):
    """n frames of PCM; ``value`` tags each frame so tests can see which ones were kept."""
    return np.full(n * FRAME_BYTES // 2, value, dtype="<i2").tobytes()


def run(detector, pcm, chunk=FRAME_BYTES):
    events = []
    for i in range(0, len(pcm), chunk):
        events.extend(detector.push(pcm[i:i + chunk]))
    return events


def tags(audio):
    """The tag value of each frame in an utterance."""
    samples = np.frombuffer(audio, dtype="<i2")
    return [int(samples[i]) for i in range(0, len(samples), FRAME_BYTES // 2)]


def test_utterance_has_lead_in_words_and_a_short_tail():
    # 20 quiet frames, 25 speech frames, then a long pause.
    script = [0.0] * 20 + [0.9] * 25 + [0.0] * 40
    detector = TurnDetector(ScriptedVAD(script), end_of_turn_ms=640, pre_roll_ms=320, tail_ms=192)
    pcm = frames(20, 1) + frames(25, 2) + frames(40, 3)
    events = run(detector, pcm)

    assert [type(e) for e in events] == [SpeechStarted, SpeechEnded]
    ended = events[1]
    kept = tags(ended.audio)
    assert kept.count(1) == 10            # 320 ms of lead-in before the first word
    assert kept.count(2) == 25            # every speech frame
    assert kept.count(3) == 6             # only 192 ms of the closing pause
    assert ended.speech_ms == 25 * FRAME_MS and not ended.forced


def test_turn_ends_only_after_the_full_pause():
    script = [0.9] * 10 + [0.0] * 21
    detector = TurnDetector(ScriptedVAD(script), end_of_turn_ms=704)   # 22 frames
    assert [type(e) for e in run(detector, frames(31))] == [SpeechStarted]
    assert [type(e) for e in run(detector, frames(1))] == [SpeechEnded]


def test_short_pauses_and_trailing_off_words_do_not_end_the_turn():
    # A 0.4 s pause, and frames between the two thresholds (a word fading out).
    script = [0.9] * 10 + [0.0] * 12 + [0.9] * 10 + [0.45] * 30 + [0.0] * 25
    detector = TurnDetector(ScriptedVAD(script), end_of_turn_ms=704)
    events = run(detector, frames(len(script)))
    assert [type(e) for e in events] == [SpeechStarted, SpeechEnded]


def test_a_blip_is_not_a_turn_and_a_short_sound_is_discarded():
    detector = TurnDetector(ScriptedVAD([0.9] * 3 + [0.0] * 30), min_speech_ms=160)
    assert run(detector, frames(33)) == []                          # never confirmed

    detector = TurnDetector(ScriptedVAD([0.9] * 5 + [0.0] * 30), min_speech_ms=160, min_utterance_ms=200)
    events = run(detector, frames(35))
    assert [type(e) for e in events] == [SpeechStarted, SpeechDiscarded]


def test_while_the_agent_talks_interrupting_takes_more():
    # 5 frames would start a turn normally; during playback 8 frames above 0.6 are needed.
    detector = TurnDetector(ScriptedVAD([0.9] * 5 + [0.0] * 10 + [0.55] * 20 + [0.9] * 8), barge_in_speech_ms=256)
    detector.playing = True
    events = run(detector, frames(43))
    assert [type(e) for e in events] == [SpeechStarted]
    assert detector.vad.calls == 43


def test_with_barge_in_off_nothing_said_during_playback_starts_a_turn():
    detector = TurnDetector(ScriptedVAD([0.99] * 60), barge_in=False)
    detector.playing = True
    assert run(detector, frames(40)) == []
    detector.playing = False
    assert [type(e) for e in run(detector, frames(10))] == [SpeechStarted]


def test_long_speech_is_cut_at_the_limit():
    detector = TurnDetector(ScriptedVAD([0.9] * 200), max_utterance_ms=3200)    # 100 frames
    events = run(detector, frames(200))
    ended = [e for e in events if isinstance(e, SpeechEnded)]
    assert ended and ended[0].forced and len(ended[0].audio) == 100 * FRAME_BYTES


@pytest.mark.parametrize("chunk", [1, 7, 333, FRAME_BYTES * 3 + 5])
def test_any_chunk_size_gives_the_same_events(chunk):
    script = [0.0] * 5 + [0.9] * 12 + [0.0] * 30
    expected = run(TurnDetector(ScriptedVAD(script)), frames(len(script)))
    # Odd chunk sizes split samples across pushes; the detector re-assembles them.
    assert run(TurnDetector(ScriptedVAD(script)), frames(len(script)), chunk=chunk) == expected


def test_reset_forgets_a_turn_in_progress():
    detector = TurnDetector(ScriptedVAD([0.9] * 10 + [0.0] * 40))
    run(detector, frames(10))
    assert detector.in_speech
    detector.reset()
    assert not detector.in_speech and run(detector, frames(40)) == []


def test_end_of_turn_can_change_mid_call():
    detector = TurnDetector(ScriptedVAD([]), end_of_turn_ms=700)
    detector.end_of_turn_ms = 1100
    assert detector.end_of_turn_ms == 1088       # whole 32 ms frames


# ── Detectors ────────────────────────────────────────────────────────────────

def _tone(seconds, amplitude, rng):
    """Noise with a voice-band envelope: loud enough to stand out from the floor."""
    n = int(16000 * seconds)
    return (rng.normal(0, 1, n) * amplitude).astype(np.float32)


def test_energy_detector_learns_the_room_and_hears_louder_sounds():
    rng = np.random.default_rng(0)
    vad = EnergyVAD()
    quiet = _tone(1.0, 10 ** (-50 / 20), rng)
    loud = _tone(0.5, 10 ** (-20 / 20), rng)
    quiet_scores = [vad(quiet[i:i + 512]) for i in range(0, len(quiet) - 512, 512)]
    loud_scores = [vad(loud[i:i + 512]) for i in range(0, len(loud) - 512, 512)]
    assert max(quiet_scores[10:]) < 0.35 and min(loud_scores) > 0.9
    assert vad(np.zeros(512, dtype=np.float32)) == 0.0


def test_silero_scores_silence_low():
    vad = create_vad("auto")
    assert isinstance(vad, SileroVAD), vad_status()
    scores = [vad(np.zeros(512, dtype=np.float32)) for _ in range(20)]
    assert all(0.0 <= s < 0.2 for s in scores)
    assert vad_status() == {"backend": "silero"}


def test_energy_backend_can_be_forced():
    assert isinstance(create_vad("energy"), EnergyVAD)
    assert vad_status("energy")["backend"] == "energy"


def test_a_missing_model_falls_back_to_the_energy_detector(monkeypatch):
    monkeypatch.setattr(turn_detection, "MODEL_PATH", turn_detection.MODEL_PATH.with_name("missing.onnx"))
    monkeypatch.setattr(turn_detection._SileroModel, "_session", None)
    monkeypatch.setattr(turn_detection._SileroModel, "_error", "")
    assert isinstance(create_vad("auto"), EnergyVAD)
    status = vad_status()
    assert status["backend"] == "energy" and "missing.onnx" in status["reason"]


def test_pcm_to_wav_is_16k_mono_16_bit():
    pcm = frames(10, 5)
    with wave.open(io.BytesIO(pcm_to_wav(pcm))) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        assert wav.readframes(wav.getnframes()) == pcm
