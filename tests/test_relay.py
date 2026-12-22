from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from voice_agent.server.routes import relay


def test_bridge_requires_own_token_and_provider(monkeypatch):
    app = FastAPI()
    app.include_router(relay.router)
    client = TestClient(app)
    path = "/relay/transcribe?language=ta-IN"
    monkeypatch.setenv("RELAY_VOICE_TOKEN", "x" * 40)
    headers = {"authorization": "Bearer " + "x" * 40, "content-type": "audio/webm"}
    assert client.post(path).status_code == 403
    monkeypatch.setattr(relay.config, "SARVAM_API_KEY", "")
    assert client.post(path, headers=headers).status_code == 503

    class MockSpeech:
        async def transcribe(self, audio, language_code, audio_format):
            assert (audio, language_code, audio_format) == (b"sample", "ta-IN", "webm")
            return SimpleNamespace(transcript="நாளை")

        async def close(self):
            pass

    monkeypatch.setattr(relay.config, "SARVAM_API_KEY", "fake")
    monkeypatch.setattr(relay, "SarvamClient", MockSpeech)
    assert client.post(path, headers=headers, content=b"sample").json() == {"text": "நாளை"}
    assert client.post(path, headers=headers, content=b"x" * 1000001).status_code == 413
