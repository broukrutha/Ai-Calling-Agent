from fastapi import FastAPI
from fastapi.testclient import TestClient

from voice_agent import config
from voice_agent.practice import router


def test_practice_isolation(monkeypatch):
    monkeypatch.setattr(config, "CAL_API_KEY", "")
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.post("/calls/outbound").status_code == 404
    assert client.post("/practice", json={"messages": []}).status_code == 422
    monkeypatch.setattr(config, "CAL_API_KEY", "unused")
    assert client.post("/practice", json={"messages": ["book"]}).status_code == 503
