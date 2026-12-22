import pytest
from langchain_core.documents import Document

from voice_agent.rag_pipeline import RAGPipeline


@pytest.mark.asyncio
async def test_hosted_help_keeps_document_retrieval_distinct(monkeypatch):
    class Store:
        ready = False

        def is_available(self):
            return self.ready

        def retrieve(self, query, k):
            if not self.ready:
                return []
            return [(Document(page_content="Example", metadata={"source": "manual"}), 1.0)]

    store = Store()
    pipeline = RAGPipeline(vector_store=store, sarvam_client=object())
    monkeypatch.delenv("VERCEL", raising=False)
    assert not (await pipeline.retrieve("hello")).context
    monkeypatch.setenv("VERCEL", "1")
    result = await pipeline.retrieve("hello")
    assert result.sources == ["Console help"] and result.chunks == 0
    store.ready = True
    assert (await pipeline.retrieve("hello")).sources == ["manual"]
