"""Small hosted collections: term-frequency cosine and the existing BM25 index."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import Counter
from dataclasses import asdict, replace

from voice_agent.contextual import index_text
from voice_agent.lexical import tokenize
from voice_agent.vector_store import Candidate, _clean_metadata, chunk_id

GUIDE = (
    "Hello! I am the AI Calling Agent. I can help with appointment requests and questions "
    "about uploaded documents. Use Playground to type or speak. Sarvam Saaras transcribes "
    "audio and Bulbul reads answers aloud. For a booking, provide a date and time and "
    "review the details before confirming. This guide does not establish availability."
)


def vector(text):
    counts = Counter(tokenize(text))
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1
    return {k: v / norm for k, v in counts.items()}


class HostedSearch:
    def __init__(self, *, sample=False):
        self.sample = sample
        self._lock = threading.RLock()
        self._revision = 0
        self._expiry = 0.0
        self._set([], 0)
        if not sample:
            from voice_agent.hosted_db import connection

            with connection() as db:
                guide = Candidate(
                    id=chunk_id("Console guide", GUIDE), text=GUIDE, metadata={"source": "Console guide"}
                )
                db.execute(
                    "INSERT INTO console_data(name,body) VALUES('chunks',?) ON CONFLICT DO NOTHING",
                    (json.dumps([asdict(guide)]),),
                )

    def _set(self, chunks, revision):
        self._chunks = {c.id: c for c in chunks}
        self._vectors = {c.id: vector(index_text(c.text, c.metadata)) for c in chunks}
        self._revision = revision

    @property
    def version(self):
        if not self.sample and time.monotonic() >= self._expiry:
            from voice_agent.hosted_db import connection

            with self._lock, connection() as db:
                row = db.execute(
                    "SELECT revision,body FROM console_data WHERE name='chunks' AND revision<>?",
                    (self._revision,),
                ).fetchone()
                if row:
                    self._set([Candidate(**c) for c in json.loads(row["body"])], row["revision"])
                self._expiry = time.monotonic() + 2
        return self._revision

    def _change(self, transform):
        with self._lock:
            if self.sample:
                self._set(transform(list(self._chunks.values())), self._revision + 1)
                return
            from voice_agent.hosted_db import connection

            with connection() as db:
                row = db.execute(
                    "SELECT revision,body FROM console_data WHERE name='chunks' FOR UPDATE"
                ).fetchone()
                chunks = transform([Candidate(**c) for c in json.loads(row["body"])])
                body = json.dumps([asdict(c) for c in chunks])
                if len(body) > 10000000:
                    from voice_agent.document_processor import IngestError

                    raise IngestError("Hosted collection exceeds 10 MB. Remove a source first.")
                db.execute("UPDATE console_data SET body=?,revision=revision+1 WHERE name='chunks'", (body,))
            self._set(chunks, row["revision"] + 1)

    def add_documents(self, docs, replace=True):
        new = {}
        for d in docs:
            meta = _clean_metadata(d.metadata)
            text = d.page_content.strip()
            if text:
                key = chunk_id(str(meta["source"]), text)
                new[key] = Candidate(key, text, meta)
        sources = {c.metadata["source"] for c in new.values()} if replace else set()
        self._change(
            lambda old: (
                [c for c in old if c.metadata["source"] not in sources and c.id not in new]
                + list(new.values())
            )
        )
        return len(new)

    def clear(self):
        self._change(lambda _: [])

    def delete_source(self, source):
        removed = []

        def keep(chunks):
            removed.extend(c.id for c in chunks if c.metadata["source"] == source)
            return [c for c in chunks if c.metadata["source"] != source]

        self._change(keep)
        return len(removed)

    def all_chunks(self):
        _ = self.version
        return list(self._chunks.values())

    def count(self):
        return len(self.all_chunks())

    def signature(self):
        return self.version, len(self._chunks)

    def contexts_for(self, ids):
        return {
            c.id: c.metadata["context"]
            for c in self.all_chunks()
            if c.id in ids and c.metadata.get("context")
        }

    def sources(self):
        counts = Counter(c.metadata["source"] for c in self.all_chunks())
        return [{"source": key, "chunks": n} for key, n in counts.most_common()]

    def is_available(self):
        return True

    def collection_info(self):
        return {
            "collection": "voice_agent_kb",
            "total_chunks": self.count(),
            "embedding_model": "Term frequency",
            "status": "ready",
            "available": True,
            "retrieval": "BM25 + cosine",
            "error": None,
        }

    def embed_queries(self, queries):
        return [vector(q) for q in queries]

    def similarity_to(self, query, ids):
        with self._lock:
            return {
                i: sum(v * self._vectors[i].get(k, 0) for k, v in query.items())
                for i in ids
                if i in self._vectors
            }

    def dense_search_vectors(self, vectors, n):
        _ = self.version
        with self._lock:
            results = []
            for q in vectors:
                scores = self.similarity_to(q, self._chunks)
                results.append(
                    [
                        replace(self._chunks[i], score=scores[i])
                        for i in sorted(scores, key=scores.get, reverse=True)[:n]
                        if scores[i] > 0
                    ]
                )
            return results
