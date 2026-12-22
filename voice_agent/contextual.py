"""
Contextual retrieval: a short, model-written context for every chunk, added
when documents are indexed (Anthropic, "Introducing Contextual Retrieval").

A chunk such as "We have treated patients since 2011" shares no words with
"how long have you been around?". Its context, for example "This chunk
introduces the clinic: its background, how long it has been treating
patients…", does. The context is embedded and keyword-indexed together with
the chunk; the answering model and the citations still see only the chunk.

All the model work happens once, at indexing time, so callers never wait for
it. It is HyDE's benefit (bridging the caller's wording and the document's)
without HyDE's extra model call on every turn. The README ("Retrieval") has
the measurements that chose it over HyDE, RRF and the alternatives.

The prompt puts the whole document first, so providers with prompt caching
reuse it across the document's chunks.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document

from voice_agent import config

logger = logging.getLogger(__name__)

CONTEXT_PROMPT = """<document>
{document}
</document>
Here is the chunk we want to situate within the whole document
<chunk>
{chunk}
</chunk>
Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk. Answer only with the succinct context and nothing else."""

_MAX_CONTEXT_CHARS = 400
_PREAMBLE = re.compile(r"^(here is|here's|context:|sure[,!.])[^\n:]*[:.]?\s*", re.I)


def index_text(text: str, metadata: dict[str, Any] | None) -> str:
    """What the search indexes see for a chunk: its context, then the chunk."""
    context = str((metadata or {}).get("context") or "").strip()
    return f"{context}\n{text}" if context else text


def _clean(reply: str) -> str:
    text = _PREAMBLE.sub("", (reply or "").strip()).strip().strip('"').strip()
    text = " ".join(text.split())
    if len(text) > _MAX_CONTEXT_CHARS:
        cut = text[:_MAX_CONTEXT_CHARS].rsplit(". ", 1)[0]
        text = cut if cut.endswith(".") else cut + "."
    return text


def _document_window(chunks: list[str], position: int, limit: int) -> str:
    """The whole document, or as much around the chunk as fits in ``limit`` characters."""
    whole = "\n\n".join(chunks)
    if len(whole) <= limit:
        return whole
    window, left, right = [chunks[position]], position - 1, position + 1
    size = len(chunks[position])
    while (left >= 0 or right < len(chunks)) and size < limit:
        if left >= 0 and size + len(chunks[left]) <= limit:
            window.insert(0, chunks[left])
            size += len(chunks[left])
        if right < len(chunks) and size + len(chunks[right]) <= limit:
            window.append(chunks[right])
            size += len(chunks[right])
        left, right = left - 1, right + 1
    return "\n\n".join(window)


async def add_context(
    docs: list[Document],
    client: Any,
    *,
    existing: Callable[[list[str]], dict[str, str]] | None = None,
    concurrency: int | None = None,
    max_document_chars: int | None = None,
) -> tuple[list[Document], dict[str, int]]:
    """
    Give every chunk a ``context`` in its metadata. ``client.complete`` writes
    new ones; ``existing(chunk_ids)`` returns contexts already stored for
    unchanged chunks, which are reused instead of paying for them again.
    A chunk whose model call fails is indexed without context, never dropped.
    """
    from voice_agent.vector_store import chunk_id

    stats = {"generated": 0, "reused": 0, "failed": 0}
    if not docs:
        return docs, stats
    ids = [chunk_id(str(doc.metadata.get("source", "unknown")), doc.page_content.strip()) for doc in docs]
    known = existing(ids) if existing is not None else {}
    by_source: dict[str, list[int]] = defaultdict(list)
    for position, doc in enumerate(docs):
        by_source[str(doc.metadata.get("source", "unknown"))].append(position)
    limit = max_document_chars or config.CONTEXT_MAX_DOCUMENT_CHARS
    gate = asyncio.Semaphore(max(concurrency or config.CONTEXT_CONCURRENCY, 1))

    async def contextualise(position: int, document: str) -> None:
        doc = docs[position]
        if known.get(ids[position]):
            doc.metadata["context"] = known[ids[position]]
            stats["reused"] += 1
            return
        prompt = CONTEXT_PROMPT.format(document=document, chunk=doc.page_content)
        async with gate:
            try:
                result = await client.complete([{"role": "user", "content": prompt}], max_tokens=150, temperature=0.0)
                context = _clean(getattr(result, "answer", ""))
            except Exception as exc:  # one failed chunk must not fail the upload
                logger.warning("Could not write a search context for a chunk (%s): indexing it without one.", exc)
                context = ""
        if context:
            doc.metadata["context"] = context
            stats["generated"] += 1
        else:
            stats["failed"] += 1

    jobs = []
    for positions in by_source.values():
        texts = [docs[position].page_content for position in positions]
        for offset, position in enumerate(positions):
            jobs.append(contextualise(position, _document_window(texts, offset, limit)))
    await asyncio.gather(*jobs)
    logger.info("Search context: %d written, %d reused, %d without", stats["generated"], stats["reused"], stats["failed"])
    return docs, stats


# ── Speech-to-text repairs (query side, no model call) ─────────────────────────

_SPELLED = re.compile(r"\b[a-z](?:\s+[a-z]){1,}\b", re.I)


def join_spelled_letters(question: str) -> str:
    """
    Speech-to-text often spells acronyms out: "no cost e m i", "full mouth o p g".
    Join runs of two or more single letters ("emi", "opg") so they match the
    documents. Runs made only of the words "a" and "i" are left alone.
    """
    def join(match: re.Match[str]) -> str:
        letters = match.group(0).split()
        if {letter.lower() for letter in letters} <= {"a", "i"}:
            return match.group(0)
        return "".join(letters)

    return _SPELLED.sub(join, question)
