"""
LangSmith observability (optional).

    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=lsv2_...
    LANGSMITH_PROJECT=ai-calling-agent        # optional

Every conversation turn the console and the voice pipeline record locally
(``tracing.record``) is also sent to LangSmith as one trace:

    voice_turn / text_turn      chain       question → answer; call metadata
      ├─ speech_to_text         tool        voice turns
      ├─ retrieve               retriever   the passages, rendered as documents
      ├─ llm                    llm         the exact messages, token usage, model, first-token time
      └─ text_to_speech         tool        voice turns

The tree is built when the turn ends, from the stage durations the pipeline
measured, so streaming code is untouched and a slow or unreachable LangSmith
can never delay a caller (the SDK sends in a background thread). Turns of one
call share ``session_id``, which LangSmith shows as a thread. A turn's run id
is derived from its local trace id, so a caller's thumbs up or down reaches the
same run as feedback.

Privacy: emails and phone numbers are masked before anything leaves the
server, and ``TRACE_STORE_TEXT=false`` replaces all question, answer and
passage text with "[hidden]".
"""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlparse

from voice_agent import config

logger = logging.getLogger(__name__)

_NAMESPACE = uuid.UUID("8f3c2f86-6f5e-4a3c-9a4e-3b1d2c7e5a10")
_TEXT_KEYS = {"question", "answer", "query", "content", "page_content", "text", "transcript", "reference"}
_client: Any = None
_lock = threading.Lock()


def enabled() -> bool:
    return bool(config.LANGSMITH_TRACING and config.LANGSMITH_API_KEY)


def status() -> dict[str, Any]:
    """For /health and the console: is LangSmith on, and where do traces go."""
    endpoint = config.LANGSMITH_ENDPOINT or "https://api.smith.langchain.com"
    return {
        "langsmith": "on" if enabled() else ("missing_key" if config.LANGSMITH_TRACING else "off"),
        "project": config.LANGSMITH_PROJECT,
        "host": urlparse(endpoint).hostname or "",
    }


def run_id_for(trace_id: str) -> uuid.UUID:
    """The LangSmith run id of a turn, derived from its local trace id (stable, so feedback finds it)."""
    return uuid.uuid5(_NAMESPACE, trace_id)


def mask(data: Any) -> Any:
    """Mask emails and phone numbers everywhere; hide text entirely when TRACE_STORE_TEXT is off."""
    from voice_agent.logging_config import mask_email, mask_phone

    def walk(value: Any, key: str = "") -> Any:
        if isinstance(value, dict):
            return {k: walk(v, k) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [walk(v, key) for v in value]
        if isinstance(value, str):
            if not config.TRACE_STORE_TEXT and key in _TEXT_KEYS:
                return "[hidden]"
            return mask_phone(mask_email(value))
        return value

    return walk(data)


def get_client() -> Any:
    """The LangSmith client, created on first use with masking applied to every run."""
    global _client
    with _lock:
        if _client is None:
            from langsmith import Client

            _client = Client(
                api_key=config.LANGSMITH_API_KEY,
                api_url=config.LANGSMITH_ENDPOINT or None,
                hide_inputs=mask,
                hide_outputs=mask,
            )
        return _client


def _iso(moment: datetime) -> str:
    return moment.isoformat()


def build_turn(trace: dict[str, Any], client: Any, ended: datetime | None = None) -> Any:
    """The LangSmith run tree for one recorded turn (not yet posted)."""
    from langsmith.run_trees import RunTree

    ended = ended or datetime.now(timezone.utc)
    ms = lambda key: float(trace.get(key) or 0.0)  # noqa: E731
    total = max(ms("total_ms"), ms("first_audio_ms"), 1.0)
    started = ended - timedelta(milliseconds=total)
    channel = str(trace.get("channel") or "text")
    kind = str(trace.get("kind") or "answer")
    question, answer = str(trace.get("question") or ""), str(trace.get("answer") or "")
    metadata = {
        "session_id": trace.get("session_id") or "",          # LangSmith groups a call's turns into a thread
        "channel": channel,
        "kind": kind,
        "language": trace.get("language") or "",
        "prompt_version": trace.get("prompt_version") or config.PROMPT_VERSION,
        "cached": bool(trace.get("cached")),
        "followup": bool(trace.get("followup")),
        "fallback": bool(trace.get("fallback")),
        "cost_inr": float(trace.get("cost_inr") or 0.0),
        "first_audio_ms": ms("first_audio_ms") or None,
        "total_ms": ms("total_ms"),
        "local_trace_id": trace.get("id", ""),
    }
    root = RunTree(
        id=run_id_for(str(trace["id"])),
        name=f"{channel}_turn",
        run_type="chain",
        inputs={"question": question, "language": trace.get("language") or ""},
        outputs={"answer": answer, "kind": kind},
        error=trace.get("error") or None,
        start_time=started,
        end_time=ended,
        tags=[channel, kind] + (["cached"] if trace.get("cached") else []),
        extra={"metadata": metadata},
        project_name=config.LANGSMITH_PROJECT,
        client=client,
    )

    cursor = started
    if ms("stt_ms"):
        stage_end = cursor + timedelta(milliseconds=ms("stt_ms"))
        root.create_child("speech_to_text", "tool", inputs={"audio": "[caller recording]"},
                          outputs={"transcript": question}, start_time=cursor, end_time=stage_end)
        cursor = stage_end
    if ms("retrieval_ms") or trace.get("passages"):
        stage_end = cursor + timedelta(milliseconds=ms("retrieval_ms"))
        texts = trace.get("passage_texts") or []
        documents = [
            {
                "type": "Document",
                "page_content": texts[i] if i < len(texts) else "",
                "metadata": {k: v for k, v in passage.items() if v not in (None, "")},
            }
            for i, passage in enumerate(trace.get("passages") or [])
        ]
        root.create_child("retrieve", "retriever", inputs={"query": trace.get("retrieval_query") or question},
                          outputs={"documents": documents}, start_time=cursor, end_time=stage_end,
                          extra={"metadata": {"followup": bool(trace.get("followup"))}})
        cursor = stage_end
    if trace.get("provider") and not trace.get("cached"):
        llm_ms = ms("llm_ms") or max(total - (cursor - started).total_seconds() * 1000, 0.0)
        stage_end = cursor + timedelta(milliseconds=llm_ms)
        tokens_in, tokens_out = int(trace.get("input_tokens") or 0), int(trace.get("output_tokens") or 0)
        llm = root.create_child(
            "llm", "llm",
            inputs={"messages": trace.get("llm_messages") or [{"role": "user", "content": question}]},
            outputs={
                "choices": [{"message": {"role": "assistant", "content": answer}}],
                "usage_metadata": {"input_tokens": tokens_in, "output_tokens": tokens_out,
                                   "total_tokens": tokens_in + tokens_out},
            },
            error=trace.get("error") or None,
            start_time=cursor, end_time=stage_end,
            extra={"metadata": {"ls_provider": trace.get("provider"), "ls_model_name": trace.get("model") or "",
                                "ls_model_type": "chat", "fallback": bool(trace.get("fallback"))}},
        )
        if ms("first_token_ms"):
            llm.add_event({"name": "new_token", "time": _iso(cursor + timedelta(milliseconds=ms("first_token_ms")))})
    if ms("tts_ms"):
        stage_start = max(ended - timedelta(milliseconds=ms("tts_ms")), started)
        root.create_child("text_to_speech", "tool", inputs={"text": answer},
                          outputs={"first_audio_ms": ms("first_audio_ms")}, start_time=stage_start, end_time=ended)
    return root


def export_turn(trace: dict[str, Any], client: Any = None) -> None:
    """Send one turn to LangSmith. Never raises: observability must not break a call."""
    if client is None and not enabled():
        return
    try:
        build_turn(trace, client or get_client()).post(exclude_child_runs=False)
    except Exception:
        logger.warning("LangSmith export failed for one turn", exc_info=True)


def export_search(query: str, retrieval: Any, channel: str = "phone", client: Any = None) -> None:
    """Send one knowledge-base search made by the phone agent's tool as a retriever run. Never raises."""
    if client is None and not enabled():
        return
    try:
        from langsmith.run_trees import RunTree

        ended = datetime.now(timezone.utc)
        documents = [
            {"type": "Document", "page_content": passage.text,
             "metadata": {"source": passage.source, "section": passage.section, "score": round(passage.dense_score, 3)}}
            for passage in retrieval.passages
        ]
        RunTree(
            name=f"{channel}_knowledge_search", run_type="retriever",
            inputs={"query": query}, outputs={"documents": documents},
            start_time=ended - timedelta(milliseconds=float(retrieval.latency_ms or 0.0)), end_time=ended,
            tags=[channel, "tool"], extra={"metadata": {"channel": channel, "followup": bool(retrieval.followup)}},
            project_name=config.LANGSMITH_PROJECT, client=client or get_client(),
        ).post()
    except Exception:
        logger.warning("LangSmith export failed for a search", exc_info=True)


def send_feedback(trace_id: str, rating: int, comment: str = "", client: Any = None) -> None:
    """Forward a caller's rating to the turn's LangSmith run. Never raises."""
    if client is None and not enabled():
        return
    try:
        (client or get_client()).create_feedback(
            run_id=run_id_for(trace_id), key="caller_rating", score=1 if rating == 1 else 0,
            comment=mask({"text": comment})["text"] if comment else None,
        )
    except Exception:
        logger.warning("LangSmith feedback failed", exc_info=True)


def flush() -> None:
    """Send anything still queued (on shutdown)."""
    if _client is not None:
        try:
            _client.flush()
        except Exception:
            logger.debug("LangSmith flush failed", exc_info=True)
