"""LangSmith export: run tree shape, masking, threads, feedback, and never breaking a call."""

import pytest
from langchain_core.documents import Document

from tests.fakes import FakeProviderClient, HashingEmbedder
from voice_agent import config, observability, tracing
from voice_agent.pipeline import ConversationSession, VoiceAgent
from voice_agent.rag_pipeline import RAGPipeline
from voice_agent.vector_store import VectorStore


class FakeLangSmith:
    def __init__(self):
        self.runs = []
        self.feedback = []

    def create_run(self, **run):
        self.runs.append(run)

    def create_feedback(self, **feedback):
        self.feedback.append(feedback)


def by_name(runs):
    return {run["name"]: run for run in runs}


@pytest.fixture
def langsmith_on(monkeypatch):
    fake = FakeLangSmith()
    monkeypatch.setattr(config, "LANGSMITH_TRACING", True)
    monkeypatch.setattr(config, "LANGSMITH_API_KEY", "lsv2_test")
    monkeypatch.setattr(observability, "get_client", lambda: fake)
    return fake


TURN = {
    "id": "abc123", "channel": "voice", "session_id": "call-1", "kind": "answer", "language": "en-IN",
    "question": "Do you accept insurance?", "answer": "Yes, Star Health is cashless.",
    "retrieval_query": "Do you accept insurance?", "provider": "groq", "model": "openai/gpt-oss-120b",
    "passages": [{"source": "faq.md", "section": "Payment", "score": 0.61}],
    "passage_texts": ["We are a cashless network provider for Star Health."],
    "llm_messages": [{"role": "system", "content": "You are…"}, {"role": "user", "content": "Do you accept insurance?"}],
    "stt_ms": 300, "retrieval_ms": 6, "llm_ms": 700, "first_token_ms": 250, "tts_ms": 400,
    "first_audio_ms": 1100, "total_ms": 1600, "input_tokens": 400, "output_tokens": 30, "cost_inr": 0.01,
}


def test_turn_becomes_one_trace_with_stage_runs():
    fake = FakeLangSmith()
    observability.export_turn(dict(TURN), client=fake)
    runs = by_name(fake.runs)
    assert set(runs) == {"voice_turn", "speech_to_text", "retrieve", "llm", "text_to_speech"}
    root = runs["voice_turn"]
    assert root["id"] == observability.run_id_for("abc123") and root["run_type"] == "chain"
    assert root["extra"]["metadata"]["session_id"] == "call-1"              # LangSmith thread
    assert all(run["trace_id"] == root["id"] for run in fake.runs)
    assert all(run.get("parent_run_id") == root["id"] for run in fake.runs if run is not root)
    retrieve = runs["retrieve"]
    assert retrieve["run_type"] == "retriever"
    assert retrieve["outputs"]["documents"][0]["page_content"].startswith("We are a cashless")
    llm = runs["llm"]
    assert llm["run_type"] == "llm" and llm["inputs"]["messages"][0]["role"] == "system"
    assert llm["outputs"]["usage_metadata"]["total_tokens"] == 430
    assert llm["extra"]["metadata"]["ls_model_name"] == "openai/gpt-oss-120b"
    assert any(event["name"] == "new_token" for event in llm.get("events") or [])
    # Stages are laid out in order inside the turn.
    assert root["start_time"] <= runs["speech_to_text"]["start_time"] < runs["retrieve"]["start_time"] < llm["start_time"]
    assert llm["end_time"] <= root["end_time"]


def test_cached_or_typed_turns_have_only_the_stages_that_ran():
    fake = FakeLangSmith()
    turn = {**TURN, "id": "t2", "channel": "text", "cached": True, "stt_ms": 0, "tts_ms": 0, "first_audio_ms": 0}
    observability.export_turn(turn, client=fake)
    assert set(by_name(fake.runs)) == {"text_turn", "retrieve"}


def test_masking_hides_contacts_and_respects_text_off(monkeypatch):
    masked = observability.mask({"question": "Call me on +91 98765 43210 or a@b.com", "n": 3})
    assert "98765" not in masked["question"] and "a@b.com" not in masked["question"] and masked["n"] == 3
    monkeypatch.setattr(config, "TRACE_STORE_TEXT", False)
    hidden = observability.mask({"inputs": {"question": "secret"}, "documents": [{"page_content": "x", "metadata": {"source": "f"}}]})
    assert hidden["inputs"]["question"] == "[hidden]" and hidden["documents"][0]["page_content"] == "[hidden]"
    assert hidden["documents"][0]["metadata"]["source"] == "f"


def test_off_by_default_and_failures_never_raise(monkeypatch):
    assert not observability.enabled() and observability.status()["langsmith"] == "off"
    observability.export_turn(dict(TURN))                                    # disabled: nothing happens

    class Broken:
        def create_run(self, **run):
            raise ConnectionError("LangSmith unreachable")

        def create_feedback(self, **feedback):
            raise ConnectionError("LangSmith unreachable")

    observability.export_turn(dict(TURN), client=Broken())                   # logged, not raised
    observability.send_feedback("abc123", 1, client=Broken())


async def test_a_real_voice_turn_and_its_rating_reach_langsmith(tmp_path, langsmith_on):
    store = VectorStore(persist_dir=str(tmp_path / "kb"), embedding_function=HashingEmbedder())
    store.add_documents([Document(page_content="Our office is open nine to five on weekdays.", metadata={"source": "faq.txt"})])
    client = FakeProviderClient(transcript="When are you open?")
    agent = VoiceAgent(rag_pipeline=RAGPipeline(vector_store=store, sarvam_client=client), sarvam_client=client)
    done = [e async for e in agent.run_stream(b"x" * 4000, session=ConversationSession(session_id="call-9"), audio_seconds=2.0)][-1]

    runs = by_name(langsmith_on.runs)
    assert runs["voice_turn"]["id"] == observability.run_id_for(done["trace_id"])
    assert runs["voice_turn"]["extra"]["metadata"]["session_id"] == "call-9"
    assert "nine to five" in runs["retrieve"]["outputs"]["documents"][0]["page_content"]
    assert runs["llm"]["inputs"]["messages"][-1]["content"].endswith("When are you open?")

    assert tracing.set_feedback(done["trace_id"], 1)
    observability.send_feedback(done["trace_id"], 1)
    assert langsmith_on.feedback == [{"run_id": observability.run_id_for(done["trace_id"]), "key": "caller_rating",
                                      "score": 1, "comment": None}]


def test_health_reports_langsmith(client_factory=None):
    status = observability.status()
    assert set(status) == {"langsmith", "project", "host"} and status["host"] == "api.smith.langchain.com"
