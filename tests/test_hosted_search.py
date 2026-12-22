from langchain_core.documents import Document

from voice_agent.hosted_search import HostedSearch


def test_hosted_index_replaces_sources_and_invalidates_cache():
    index = HostedSearch(sample=True)
    old = index.signature()
    doc = Document(page_content="Garden opens on Sundays", metadata={"source": "Hours"})
    assert index.add_documents([doc, doc]) == 1
    assert index.signature() != old
    queries = index.embed_queries(["garden", "spaceflight"])
    hits, misses = index.dense_search_vectors(queries, 3)
    assert hits[0].text == doc.page_content
    assert not misses
    index.add_documents([Document(page_content="Closed", metadata=doc.metadata)])
    assert index.count() == 1
    assert index.dense_search_vectors(queries, 3) == [[], []]
    assert index.delete_source("Hours") == 1
    assert index.count() == 0
