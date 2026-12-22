import pytest
from langchain_core.documents import Document

from voice_agent.hosted_search import HostedSearch
from voice_agent.rag_pipeline import RAGPipeline


@pytest.mark.asyncio
async def test_hosted_help_keeps_document_retrieval_distinct(monkeypatch):
    store = HostedSearch(sample=True)
    pipeline = RAGPipeline(vector_store=store, sarvam_client=object())
    monkeypatch.setattr(store, "is_available", lambda: False)
    monkeypatch.delenv("VERCEL", raising=False)
    assert not (await pipeline.retrieve("hello")).context

    monkeypatch.setenv("VERCEL", "1")
    result = await pipeline.retrieve("hello")
    assert result.query == "hello"
    assert "Playground" in result.context and "unavailable" in result.context
    assert result.sources == ["Console help"]
    assert result.chunks == 0 and result.citations == []

    # An available but empty index should not report an outage.
    monkeypatch.setattr(store, "is_available", lambda: True)
    assert not (await pipeline.retrieve("hello")).context
    store.add_documents([Document(page_content="Garden hours", metadata={"source": "manual"})])
    result = await pipeline.retrieve("Garden hours", k=1)
    assert result.sources == ["manual"] and result.chunks == 1
    assert result.citations[0]["source"] == "manual"
    assert "Console help" not in result.context
