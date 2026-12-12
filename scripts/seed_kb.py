"""
Load documents into the knowledge base from the command line.

    python scripts/seed_kb.py sample_doc/knowledge_base.txt sample_doc/clinic_faq.md
    python scripts/seed_kb.py brochure.pdf https://example.com/faq

Useful for first-time setup and for seeding a container. Re-running with the
same file replaces its previous passages, so it also applies chunking changes.

When an LLM is configured, every passage also gets a one-line search context
(contextual retrieval); passages that did not change keep the one they have.
Pass --no-context to skip that.
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_agent.document_processor import IngestError, ingest  # noqa: E402
from voice_agent.logging_config import configure_logging  # noqa: E402
from voice_agent.vector_store import VectorStore  # noqa: E402


async def _contextualise(docs, store, client):
    from voice_agent.contextual import add_context

    docs, stats = await add_context(docs, client, existing=store.contexts_for)
    return docs, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Add files or web pages to the knowledge base.")
    parser.add_argument("sources", nargs="+", help="paths to .pdf / .txt / .md files, or http(s) URLs")
    parser.add_argument("--no-context", action="store_true", help="skip the LLM-written search context per passage")
    args = parser.parse_args()

    configure_logging()
    store = VectorStore()
    if not store.is_available():
        print(f"The knowledge base is unavailable: {store.init_error}")
        return 1
    return asyncio.run(_seed(args, store))


async def _seed(args, store) -> int:
    from voice_agent import config

    client = None
    if config.CONTEXTUAL_RETRIEVAL and not args.no_context and config.SARVAM_API_KEY:
        from voice_agent.sarvam_client import SarvamClient

        client = SarvamClient()
    failed = 0
    for source in args.sources:
        kind = "url" if source.startswith(("http://", "https://")) else "file"
        if kind == "file":
            source = str(Path(source))
        try:
            docs = ingest(source, kind)
        except IngestError as exc:
            print(f"  FAIL  {source}: {exc}")
            failed += 1
            continue
        note = ""
        if client is not None:
            docs, stats = await _contextualise(docs, store, client)
            note = f", {stats['generated'] + stats['reused']} with search context"
        chunks = store.add_documents(docs)
        print(f"  ok    {source}: {chunks} passages{note}")
    if client is not None:
        await client.close()
    print(f"Knowledge base now holds {store.count()} passages.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
