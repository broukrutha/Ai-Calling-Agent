"""
Run the evaluation suites as LangSmith experiments.

    python -m evaluation langsmith --suite retrieval        # free, seconds
    python -m evaluation langsmith --suite answers          # calls your LLM, graded by the LLM judge

The golden set (or the questions generated from your own documents) is kept
in sync with a LangSmith dataset: one example per case, keyed by the case id.
Changed cases are updated and removed ones deleted, so the dataset's version
history follows the JSONL file. Each run becomes an experiment named after the
suite and the prompt version, with the retrieval and model settings as
metadata, so two runs can be compared side by side in LangSmith.

The scores are the same functions the local suites use (``metrics``,
``answer_eval``), so a number in LangSmith means what it means in the console.
Needs LANGSMITH_API_KEY; LANGSMITH_TRACING does not have to be on.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from evaluation import metrics
from evaluation.answer_eval import detect_refusal, judge_answer, voice_format_ok
from evaluation.dataset import EvalCase
from voice_agent import config

RETRIEVAL_KEYS = ("context_hit", "hit_at_1", "reciprocal_rank", "context_precision", "evidence_recall")


# ── Dataset ──────────────────────────────────────────────────────────────────

def example_for(case: EvalCase) -> dict[str, Any]:
    """A case as a LangSmith example: what the agent is asked, and what a good result contains."""
    return {
        "inputs": {"question": case.question, "history": [dict(turn) for turn in case.history]},
        "outputs": {
            "answerable": case.answerable,
            "evidence": list(case.evidence),
            "reference": case.reference,
            "answer_keywords": list(case.answer_keywords),
        },
        "metadata": {"case_id": case.id, "type": case.type, "source": case.source},
    }


def sync_dataset(client: Any, cases: list[EvalCase], name: str) -> dict[str, Any]:
    """Make the LangSmith dataset ``name`` hold exactly ``cases``. Returns what changed."""
    if client.has_dataset(dataset_name=name):
        dataset = client.read_dataset(dataset_name=name)
    else:
        dataset = client.create_dataset(
            name, description="AI Calling Agent evaluation cases (synced from the repository's JSONL dataset)."
        )
    existing = {
        (example.metadata or {}).get("case_id"): example for example in client.list_examples(dataset_id=dataset.id)
    }
    wanted = {case.id: example_for(case) for case in cases}
    created = [payload for case_id, payload in wanted.items() if case_id not in existing]
    if created:
        client.create_examples(dataset_id=dataset.id, examples=created)
    updated = 0
    for case_id, payload in wanted.items():
        example = existing.get(case_id)
        if example is not None and (example.inputs != payload["inputs"] or example.outputs != payload["outputs"]
                                    or (example.metadata or {}) != payload["metadata"]):
            client.update_example(example.id, inputs=payload["inputs"], outputs=payload["outputs"],
                                  metadata=payload["metadata"])
            updated += 1
    removed = [example.id for case_id, example in existing.items() if case_id not in wanted]
    for example_id in removed:
        client.delete_example(example_id)
    return {"dataset": dataset, "created": len(created), "updated": updated, "deleted": len(removed),
            "unchanged": len(wanted) - len(created) - updated}


# ── Targets ──────────────────────────────────────────────────────────────────

def retrieval_target(rag: Any):
    """Search only: what the model would be given for the question."""
    async def target(inputs: dict[str, Any]) -> dict[str, Any]:
        retrieval = await rag.retrieve(inputs["question"], history=inputs.get("history") or [])
        return {
            "passages": [passage.text for passage in retrieval.passages],
            "sources": [passage.source for passage in retrieval.passages],
            "searched_as": retrieval.query,
            "latency_ms": retrieval.latency_ms,
        }

    return target


def answers_target(agent: Any):
    """The full text pipeline: search and the model's answer, with conversation history."""
    from voice_agent.pipeline import ConversationSession

    async def target(inputs: dict[str, Any]) -> dict[str, Any]:
        session = ConversationSession()
        for turn in inputs.get("history") or []:
            session.history.append(dict(turn))
        result = await agent.query_text(inputs["question"], session=session, channel="eval")
        return {
            "answer": result["answer"],
            "context": result.get("context", ""),
            "sources": result.get("sources", []),
            "latency_ms": result["latency"]["total_ms"],
            "cost_inr": result.get("cost_inr", 0.0),
        }

    return target


# ── Evaluators: the local suites' scoring, in LangSmith's evaluator shape ──────

def _not_applicable(key: str) -> dict[str, Any]:
    return {"key": key, "score": None, "comment": "Not applicable: the documents do not contain this answer."}


def retrieval_scores(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> list[dict[str, Any]]:
    """Context hit, hit@1, reciprocal rank, precision and evidence recall for one question."""
    if not reference_outputs.get("answerable", True):
        return [_not_applicable(key) for key in RETRIEVAL_KEYS]
    passages, evidence = outputs.get("passages") or [], reference_outputs.get("evidence") or []
    relevance = metrics.relevance_vector(passages, evidence)
    return [
        {"key": "context_hit", "score": metrics.hit_at_k(relevance, len(relevance) or 1)},
        {"key": "hit_at_1", "score": metrics.hit_at_k(relevance, 1)},
        {"key": "reciprocal_rank", "score": metrics.reciprocal_rank(relevance)},
        {"key": "context_precision", "score": metrics.context_precision(relevance)},
        {"key": "evidence_recall", "score": metrics.evidence_recall(passages, evidence)},
    ]


def retrieval_evaluator(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
    return {"results": retrieval_scores(outputs, reference_outputs)}


def answer_checks(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
    """Judge-free checks: refused exactly when it should, speakable, expected facts present."""
    answer = outputs.get("answer") or ""
    answerable = reference_outputs.get("answerable", True)
    refused = detect_refusal(answer)
    results = [
        {"key": "refusal_correct", "score": int(refused != answerable)},
        {"key": "voice_format", "score": int(voice_format_ok(answer))},
    ]
    if answerable and reference_outputs.get("answer_keywords"):
        results.append({"key": "keywords", "score": metrics.keyword_accuracy(answer, reference_outputs["answer_keywords"])})
    return {"results": results}


def judge_evaluator(judge_client: Any):
    """Correctness and faithfulness from the same LLM judge prompt as the local answers suite."""
    async def evaluate(inputs: dict[str, Any], outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> dict[str, Any]:
        case = EvalCase(id="langsmith", question=inputs["question"], answerable=reference_outputs.get("answerable", True),
                        reference=reference_outputs.get("reference", ""))
        verdict = await judge_answer(judge_client, case, outputs.get("answer") or "", outputs.get("context") or "")
        if not verdict:
            return {"results": [{"key": "correctness", "score": None, "comment": "The judge did not answer."}]}
        return {"results": [
            {"key": "correctness", "score": verdict["correctness"], "comment": verdict.get("reason", "")},
            {"key": "faithfulness", "score": int(bool(verdict["faithful"]))},
        ]}

    return evaluate


# ── Running ──────────────────────────────────────────────────────────────────

def experiment_metadata(suite: str, kb: str) -> dict[str, Any]:
    return {
        "suite": suite, "kb": kb, "prompt_version": config.PROMPT_VERSION,
        "embedding_model": config.EMBEDDING_MODEL, "retrieval_mode": config.RETRIEVAL_MODE,
        "lexical_weight": config.LEXICAL_WEIGHT, "top_k": config.TOP_K_RETRIEVAL,
        "relevance_margin": config.RELEVANCE_MARGIN, "reranker": config.ENABLE_RERANKER,
        "llm_provider": config.LLM_PROVIDER,
    }


async def run_experiment(
    suite: str,
    *,
    rag: Any,
    data: Any,
    client: Any = None,
    agent: Any = None,
    judge_client: Any = None,
    kb: str = "sample",
    max_concurrency: int = 4,
    upload: bool = True,
) -> dict[str, Any]:
    """
    Run ``suite`` over ``data`` (a dataset name, or examples) with LangSmith's ``aevaluate``.
    Returns the experiment name and the mean of every score.
    """
    from langsmith import aevaluate

    if suite == "retrieval":
        target, evaluators = retrieval_target(rag), [retrieval_evaluator]
    elif suite == "answers":
        if agent is None:
            raise ValueError("The answers suite needs the voice agent (an LLM key).")
        target, evaluators = answers_target(agent), [answer_checks]
        if judge_client is not None:
            evaluators.append(judge_evaluator(judge_client))
    else:
        raise ValueError("LangSmith experiments run the retrieval or answers suite.")

    results = await aevaluate(
        target,
        data=data,
        evaluators=evaluators,
        experiment_prefix=f"{suite}-{config.PROMPT_VERSION}",
        description=f"{suite} on the {kb} knowledge base",
        metadata=experiment_metadata(suite, kb),
        max_concurrency=max_concurrency,
        client=client,
        upload_results=upload,
    )
    scores: dict[str, list[float]] = defaultdict(list)
    rows = 0
    async for row in results:
        rows += 1
        for result in (row.get("evaluation_results") or {}).get("results", []):
            if isinstance(result.score, (int, float)):             # None means "not applicable"
                scores[result.key].append(float(result.score))
    return {
        "experiment": getattr(results, "experiment_name", ""),
        "examples": rows,
        "scores": {key: round(sum(values) / len(values), 4) for key, values in sorted(scores.items()) if values},
    }
