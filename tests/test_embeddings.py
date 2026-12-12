"""Embeddings: the length-aware ONNX model, the query cache, and opening older indexes."""

import os

import chromadb
import numpy as np
import pytest
from langchain_core.documents import Document

from tests.fakes import HashingEmbedder
from voice_agent.embeddings import QueryCache, build_embedder
from voice_agent.vector_store import VectorStore


class CountingEmbedder(HashingEmbedder):
    def __init__(self):
        self.calls = []

    def __call__(self, input):  # noqa: A002
        self.calls.append(list(input))
        return super().__call__(input)


def test_query_cache_reuses_vectors_and_batches_the_rest():
    embedder = CountingEmbedder()
    cache = QueryCache(embedder, size=2)
    first = cache.embed(["Opening hours?", "Parking?"])
    again = cache.embed(["  opening   HOURS? ", "Prices?"])          # same question, different spacing/case
    assert embedder.calls == [["Opening hours?", "Parking?"], ["Prices?"]]
    assert np.allclose(first[0], again[0])
    assert (cache.hits, cache.misses) == (1, 3)
    cache.embed(["Parking?"])                                         # evicted: the cache holds two
    assert embedder.calls[-1] == ["Parking?"]


def test_store_embeds_each_query_once_per_search(tmp_path):
    embedder = CountingEmbedder()
    store = VectorStore(persist_dir=str(tmp_path / "kb"), embedding_function=embedder)
    store.add_documents([Document(page_content="Parking is free for visitors.", metadata={"source": "faq.txt"})])
    embedder.calls.clear()
    vectors = store.embed_queries(["Is parking free?", "Is parking free?"])
    hits = store.dense_search_vectors(vectors, 3)
    store.similarity_to(vectors[0], [hits[0][0].id])
    assert embedder.calls == [["Is parking free?"]]
    assert hits[0][0].text.startswith("Parking")


def test_indexes_built_with_a_chroma_embedding_function_still_open(tmp_path):
    """Older versions stored the embedding function inside the collection."""
    path = str(tmp_path / "old")
    legacy = chromadb.PersistentClient(path=path).create_collection(
        "voice_agent_kb", embedding_function=HashingEmbedder(), metadata={"hnsw:space": "cosine"}
    )
    legacy.add(ids=["a"], documents=["We open at nine on weekdays."])
    store = VectorStore(persist_dir=path, collection_name="voice_agent_kb", embedding_function=HashingEmbedder())
    assert store.is_available() and store.count() == 1
    assert store.dense_search(["When do you open?"], 1)[0][0].id == "a"


_MODEL = os.path.expanduser("~/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx/model.onnx")


@pytest.mark.skipif(not os.path.exists(_MODEL), reason="ONNX model not downloaded")
def test_onnx_embedder_matches_the_reference_and_ignores_padding():
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    ours = build_embedder("all-MiniLM-L6-v2", "auto")
    texts = ["Do you accept insurance?", "Root canal treatment is 6,500 rupees for a front tooth and 9,000 for a molar."]
    reference = np.array(ONNXMiniLM_L6_V2()(texts))
    batched = np.array(ours(texts))
    alone = np.array([ours([text])[0] for text in texts])           # padded to a different length
    assert np.abs(batched - reference).max() < 1e-5
    assert np.abs(batched - alone).max() < 1e-5
    assert np.allclose(np.linalg.norm(batched, axis=1), 1.0, atol=1e-5)
