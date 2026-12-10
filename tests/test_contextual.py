"""Contextual retrieval (index-time chunk contexts) and the speech-to-text query repair."""

import pytest
from langchain_core.documents import Document

from tests.fakes import FakeProviderClient, HashingEmbedder
from voice_agent import contextual
from voice_agent.rag_pipeline import HybridRetriever
from voice_agent.vector_store import VectorStore, chunk_id


@pytest.mark.parametrize("spoken,expected", [
    ("do you have no cost e m i", "do you have no cost emi"),
    ("what is the fee for a full mouth o p g", "what is the fee for a full mouth opg"),
    ("can I pay by U P I", "can I pay by UPI"),
    ("can i a ask something", "can i a ask something"),         # only "a"/"i": ordinary words, left alone
    ("how much is a root canal", "how much is a root canal"),
])
def test_spelled_letters_are_joined(spoken, expected):
    assert contextual.join_spelled_letters(spoken) == expected


def _docs():
    return [
        Document(page_content="Clinic › About\nWe have treated patients since 2011.", metadata={"source": "faq.md"}),
        Document(page_content="Clinic › Prices\nCleaning costs 1,200 rupees.", metadata={"source": "faq.md"}),
    ]


async def test_every_chunk_gets_a_context_from_one_prompt_with_the_whole_document():
    client = FakeProviderClient()
    client.context_reply = "Here is the context: This chunk is from the clinic handbook."
    docs, stats = await contextual.add_context(_docs(), client)
    assert stats == {"generated": 2, "reused": 0, "failed": 0}
    assert all(doc.metadata["context"] == "This chunk is from the clinic handbook." for doc in docs)   # preamble removed
    prompt = client.complete_calls[0][0]["content"]
    assert prompt.startswith("<document>") and "since 2011" in prompt and "1,200 rupees" in prompt   # whole document first
    assert "<chunk>" in prompt


async def test_unchanged_chunks_reuse_their_context_and_failures_never_drop_a_chunk():
    docs = _docs()
    known = {chunk_id("faq.md", docs[0].page_content): "Stored context."}
    client = FakeProviderClient()
    docs, stats = await contextual.add_context(docs, client, existing=lambda ids: {i: known[i] for i in ids if i in known})
    assert docs[0].metadata["context"] == "Stored context." and len(client.complete_calls) == 1
    assert stats["reused"] == 1 and stats["generated"] == 1

    client.llm_down = True
    fresh, stats = await contextual.add_context(_docs(), client)
    assert len(fresh) == 2 and stats["failed"] == 2 and not any("context" in doc.metadata for doc in fresh)


def test_long_documents_are_windowed_around_the_chunk():
    chunks = [f"part {i} " + "x" * 90 for i in range(50)]
    window = contextual._document_window(chunks, 25, limit=500)
    assert "part 25 " in window and len(window) <= 600 and "part 0 " not in window


def test_context_is_searchable_but_not_shown(tmp_path):
    store = VectorStore(persist_dir=str(tmp_path / "kb"), embedding_function=HashingEmbedder())
    doc = Document(page_content="Clinic › About\nWe have treated patients since 2011.",
                   metadata={"source": "faq.md", "context": "Background: how long the clinic has been operating."})
    store.add_documents([doc, Document(page_content="Clinic › Prices\nCleaning costs 1,200 rupees.",
                                       metadata={"source": "faq.md"})])
    passages, _, _ = HybridRetriever(store).search("how long has the clinic been operating")
    assert passages and "since 2011" in passages[0].text
    assert "Background" not in passages[0].text and "Background" not in passages[0].citation(1)["snippet"]
    assert store.contexts_for([passages[0].id]) == {passages[0].id: "Background: how long the clinic has been operating."}
