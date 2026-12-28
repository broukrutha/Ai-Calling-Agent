"""BM25 keyword search."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from voice_agent import lexical
from voice_agent.lexical import BM25Index, tokenize


def test_tokenize_folds_numbers_currency_stopwords_and_suffixes():
    assert tokenize("Cleaning costs ₹1,200!") == ["clean", "cost", "rupe", "1200"]
    assert tokenize("cleaning ka price kya hai?") == ["clean", "price"]
    assert tokenize("What are the braces and aligners?") == ["brace", "align"]
    assert tokenize("retrieval retrieves") == ["retriev", "retriev"]


def _index():
    return BM25Index().build(
        ["opg", "cleaning", "server"],
        [
            "Full-mouth OPG X-ray: 800 rupees.",
            "Teeth cleaning (scaling and polishing): 1,200 rupees.",
            "Start the server with python app.py. Audio is not stored on the server.",
        ],
    )


def test_rare_terms_rank_first():
    hits = _index().search("OPG x-ray price?")
    assert hits[0].id == "opg"
    assert hits[0].coverage > 0.6


def test_coverage_is_low_for_incidental_matches():
    [hit] = _index().search("How much memory does the server need?")
    assert hit.id == "server"
    assert hit.coverage < 0.5          # "memory" is unknown to the corpus and counts against it


def test_code_mixed_query_matches():
    assert _index().search("cleaning ka price kya hai")[0].id == "cleaning"


def test_parallel_queries_do_not_share_a_mutable_stemmer(monkeypatch):
    ready = Barrier(2, timeout=5)

    class Stemmer:
        def stemWord(self, word):
            self.current = word
            ready.wait()
            return self.current

    monkeypatch.setattr(lexical.snowballstemmer, "stemmer", lambda _: Stemmer())
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(tokenize, ["parallelfirst", "parallelsecond"]))
    assert results == [["parallelfirst"], ["parallelsecond"]]


def test_empty_index_and_query():
    assert BM25Index().search("anything") == []
    assert _index().search("the and of") == []


def test_business_age_uses_dated_source_evidence_only():
    originals = [
        "We have served the community\nsince 1998.",
        "How long we keep records: seven years.",
        "Discounts available since 2019.",
        "Open for business from 9 AM.",
    ]
    texts = originals.copy()
    texts[3] = "Founded in 1970. " + texts[3]  # generated context alone is insufficient
    index = BM25Index().build(["history", "records", "offers", "hours"], texts, originals=originals)
    for query in ("How long have you been in business?", "When were you founded?", "When did you first open?"):
        assert [hit.id for hit in index.search(query)] == ["history"]
    assert index.search("How long do you keep records?")[0].id == "records"
    assert index.search("How long have you been around on Fridays?")[0].id != "history"
    index.build(["new"], ["Our business was established in 2008."])
    assert index.search("How long have you been operating?")[0].id == "new"
