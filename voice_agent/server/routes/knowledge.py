from __future__ import annotations

import asyncio
import logging
import time

from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile

from voice_agent import config
from voice_agent.contextual import add_context, join_spelled_letters
from voice_agent.document_processor import ingest
from voice_agent.server.deps import AgentUnavailableError, Services, get_services
from voice_agent.server.schemas import IngestTextRequest, IngestURLRequest
from voice_agent.server.security import rate_limit, require_admin

logger = logging.getLogger(__name__)

router = APIRouter()
_admin_write = [Depends(require_admin), Depends(rate_limit("expensive"))]


async def _ingest(services: Services, source: str | bytes, kind: str, name: str) -> dict:
    """
    Parse and chunk off the event loop, give each chunk its search context
    (contextual retrieval, when an LLM is configured), then embed and store.
    """
    docs = await asyncio.to_thread(ingest, source, kind, name=name)
    with_context = 0
    if config.CONTEXTUAL_RETRIEVAL and docs and services.agent_ready:
        try:
            client = services.agent.client
        except AgentUnavailableError:
            client = None
        if client is not None:
            store = services.vector_store
            docs, stats = await add_context(docs, client, existing=store.contexts_for)
            with_context = stats["generated"] + stats["reused"]
    chunks = await asyncio.to_thread(services.vector_store.add_documents, docs)
    return {"status": "ok", "chunks_added": chunks, "source": name, "with_context": with_context}


@router.post("/ingest/text", tags=["Knowledge Base"], dependencies=_admin_write)
async def ingest_text(req: IngestTextRequest, services: Services = Depends(get_services)) -> dict:
    return await _ingest(services, req.text, "text", req.name.strip())


@router.post("/ingest/url", tags=["Knowledge Base"], dependencies=_admin_write)
async def ingest_url(req: IngestURLRequest, services: Services = Depends(get_services)) -> dict:
    return await _ingest(services, req.url.strip(), "url", req.url.strip())


@router.post("/ingest/pdf", tags=["Knowledge Base"], dependencies=_admin_write)
async def ingest_pdf(file: UploadFile = File(...), services: Services = Depends(get_services)) -> dict:
    filename = (file.filename or "uploaded.pdf").replace("\\", "/").rsplit("/", 1)[-1][:200]
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")
    data = await file.read(config.MAX_PDF_BYTES + 1)
    if len(data) > config.MAX_PDF_BYTES:
        raise HTTPException(
            status_code=413, detail=f"PDFs are limited to {config.MAX_PDF_BYTES // (1024 * 1024)} MB."
        )
    return await _ingest(services, data, "pdf", filename)


@router.get("/kb/info", tags=["Knowledge Base"], dependencies=[Depends(rate_limit())])
async def kb_info(services: Services = Depends(get_services)) -> dict:
    return services.vector_store.collection_info()


@router.get("/kb/sources", tags=["Knowledge Base"], dependencies=[Depends(require_admin)])
async def kb_sources(services: Services = Depends(get_services)) -> dict:
    sources = await asyncio.to_thread(services.vector_store.sources)
    return {"status": "ok", "sources": sources}


@router.get("/kb/search", tags=["Knowledge Base"], dependencies=[Depends(require_admin), Depends(rate_limit())])
def kb_search(
    response: Response,
    q: str = Query(min_length=1, max_length=500),
    k: int | None = Query(default=None, ge=1, le=10),
    repair: bool = True,
    services: Services = Depends(get_services),
) -> dict:
    """Preview retrieval without an LLM. Set repair=false to compare the same index."""
    q = q.strip()
    if not q:
        raise HTTPException(status_code=422, detail="Enter a search question.")
    response.headers["Cache-Control"] = "private, no-store"
    # This synchronous route keeps cold model startup and retrieval off the event loop.
    store = services.vector_store
    if not store.is_available():
        raise HTTPException(status_code=503, detail="The knowledge base is unavailable: the embedding model could not be loaded.")
    started = time.perf_counter()
    passages, searched, _ = services.retriever.search(q, k=k, repair=repair)
    hybrid = config.RETRIEVAL_MODE == "hybrid" and config.LEXICAL_WEIGHT > 0
    return {
        "status": "ok",
        "query": searched,
        "repair_applied": searched != join_spelled_letters(q),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "citations": [
            {
                **passage.citation(number),
                "text": passage.text,
                "keyword_coverage": round(passage.lexical_score, 3) if hybrid else None,
            }
            for number, passage in enumerate(passages, start=1)
        ],
    }


@router.delete("/kb/sources", tags=["Knowledge Base"], dependencies=[Depends(require_admin)])
async def kb_delete_source(
    source: str = Query(min_length=1, max_length=2048), services: Services = Depends(get_services)
) -> dict:
    removed = await asyncio.to_thread(services.vector_store.delete_source, source)
    if not removed:
        raise HTTPException(status_code=404, detail="No such source in the knowledge base.")
    return {"status": "ok", "chunks_removed": removed}


@router.delete("/kb/clear", tags=["Knowledge Base"], dependencies=[Depends(require_admin)])
async def kb_clear(services: Services = Depends(get_services)) -> dict:
    await asyncio.to_thread(services.vector_store.clear)
    logger.warning("Knowledge base cleared by an admin.")
    return {"status": "ok", "message": "Knowledge base cleared."}
