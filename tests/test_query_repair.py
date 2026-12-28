"""Search repairs must be grounded in the current documents and leave caller input intact."""

import pytest
from langchain_core.documents import Document

from tests.fakes import FakeProviderClient, HashingEmbedder
from voice_agent import config
from voice_agent.hosted_search import HostedSearch
from voice_agent.query_repair import repair_query, vocabulary
from voice_agent.rag_pipeline import HybridRetriever, RAGPipeline
from voice_agent.vector_store import VectorStore


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("GOLDDDD", "GOLD"),
        ("gooooldddd", "gold"),
        ("cooofffeee", "coffee"),
        ("G-O-L-D-D-D", "GOLD"),
        ("g-o-l-d-d-d.org", "g-o-l-d-d-d.org"),
        ("Glod membership?", "Gold membership?"),
        ("How much is coooffee?", "How much is coffee?"),
        ("goldd membershipp", "gold membership"),
        ("gold", "gold"),
        ("cold", "cold"),  # no arbitrary substitutions
        ("gool", "gool"),
        ("form", "form"),  # exact term wins
        ("from", "from"),  # never turn a stop word into a search term
        ("123333 AB12 goldd-42 X_GOLDD", "123333 AB12 goldd-42 X_GOLDD"),
        ("goldd@example.org https://goldd.org", "goldd@example.org https://goldd.org"),
        ("GOLDd gld భారతదేశం", "GOLDd gld భారతదేశం"),
        ("gol" + "d" * 1000, "gol" + "d" * 1000),
    ],
)
def test_bounded_repairs(query, expected):
    words = vocabulary(["Gold membership includes coffee.", "form"])
    assert repair_query(query, words) == expected


def test_ambiguous_or_known_spellings_stay_unchanged():
    for words in (["gold", "goldd"], ["gold", "golddd"]):
        assert repair_query("golddd", vocabulary(words)) == "golddd"
    assert repair_query("glod", vocabulary(["gold", "glod"])) == "glod"
    assert repair_query("goooolddd", vocabulary(["gold", "goold"])) == "goooolddd"


def test_contact_details_and_codes_do_not_teach_spellings():
    words = vocabulary(["help@gold.example https://example.org/parking silver-200 MEMBERSHIP_01"])
    assert not words


@pytest.fixture(params=["hosted", "local"])
def store(request, tmp_path):
    if request.param == "hosted":
        store = HostedSearch(sample=True)
    else:
        store = VectorStore(persist_dir=str(tmp_path / "chroma"), embedding_function=HashingEmbedder())
    store.add_documents(
        [
            Document(
                page_content="Gold membership includes parking.",
                metadata={"source": "A", "context": "Platinum"},
            ),
            Document(page_content="Silver membership includes lunch.", metadata={"source": "B"}),
        ]
    )
    return store


def test_both_searches_use_repaired_text_and_refresh_together(store, monkeypatch):
    retriever = HybridRetriever(store)
    for query in ("golddddd", "glod", "g o l d d d d", "g-o-l-d-d-d"):
        hits, searched, _ = retriever.search(query)
        assert searched == "gold"
        assert hits[0].source == "A" and hits[0].lexical_score == 1
        assert hits[0].dense_score == retriever.search("gold")[0][0].dense_score
    assert retriever.search("platinumm")[1] == "platinumm"  # generated context is not a dictionary
    assert retriever.search("golddd", repair=False)[1] == "golddd"
    with monkeypatch.context() as context:
        context.setattr(config, "QUERY_TYPO_REPAIR", False)
        assert retriever.search("golddd")[1] == "golddd"
    with monkeypatch.context() as context:
        context.setattr(config, "RETRIEVAL_MODE", "dense")
        assert retriever.search("golddd")[1] == "golddd"

    store.add_documents([Document(page_content="Bronze membership.", metadata={"source": "A"})])
    assert retriever.search("golddd")[1] == "golddd"
    assert retriever.search("bronzeee")[1] == "bronze"
    store.clear()
    assert retriever.search("bronzeee")[:2] == ([], "bronzeee")


async def test_only_search_is_repaired(store):
    client = FakeProviderClient()
    result = await RAGPipeline(store, client).query("golddddd membership")
    assert result.retrieval.query == "gold membership"
    assert client.llm_calls[0]["message"] == "golddddd membership"
    assert client.llm_calls[0]["context"].startswith("[1] Gold membership")
