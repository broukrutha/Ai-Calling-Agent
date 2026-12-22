"""LangSmith experiments: dataset sync, the scorers, and a real aevaluate run (offline, no upload)."""

import logging
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

from langsmith import Client, schemas

from evaluation import langsmith_eval
from evaluation.dataset import load_cases
from evaluation.runner import build_sample_store
from tests.fakes import HashingEmbedder
from voice_agent.rag_pipeline import RAGPipeline

# The SDK keeps trying to upload the offline run's traces in the background; keep CI output readable.
logging.getLogger("langsmith").disabled = True


class FakeDatasets:
    """Just enough of the LangSmith client's dataset API, kept in memory."""

    def __init__(self):
        self.datasets, self.examples, self.calls = {}, {}, []

    def has_dataset(self, dataset_name):
        return dataset_name in self.datasets

    def read_dataset(self, dataset_name):
        return self.datasets[dataset_name]

    def create_dataset(self, name, description=""):
        self.datasets[name] = SimpleNamespace(id=uuid.uuid4(), name=name)
        return self.datasets[name]

    def list_examples(self, dataset_id):
        return [example for example in self.examples.values() if example.dataset_id == dataset_id]

    def create_examples(self, dataset_id, examples):
        self.calls.append(("create", len(examples)))
        for payload in examples:
            example_id = uuid.uuid4()
            self.examples[example_id] = SimpleNamespace(id=example_id, dataset_id=dataset_id, **payload)

    def update_example(self, example_id, inputs, outputs, metadata):
        self.calls.append(("update", example_id))
        self.examples[example_id].inputs, self.examples[example_id].outputs = inputs, outputs
        self.examples[example_id].metadata = metadata

    def delete_example(self, example_id):
        self.calls.append(("delete", example_id))
        del self.examples[example_id]


def test_dataset_follows_the_jsonl_file():
    cases = load_cases()[:6]
    fake = FakeDatasets()
    first = langsmith_eval.sync_dataset(fake, cases, "golden")
    assert (first["created"], first["updated"], first["deleted"]) == (6, 0, 0)
    again = langsmith_eval.sync_dataset(fake, cases, "golden")
    assert (again["created"], again["updated"], again["deleted"], again["unchanged"]) == (0, 0, 0, 6)
    edited = [replace(cases[0], reference="A corrected reference answer.")] + cases[1:5]   # one edited, one removed
    third = langsmith_eval.sync_dataset(fake, edited, "golden")
    assert (third["created"], third["updated"], third["deleted"]) == (0, 1, 1)
    assert len(fake.examples) == 5


def test_scorers_match_the_local_suites():
    reference = {"answerable": True, "evidence": ["40 rupees per hour"]}
    hit_second = {"passages": ["Open nine to five.", "Paid parking at the plaza, 40 rupees per hour."]}
    scores = {r["key"]: r["score"] for r in langsmith_eval.retrieval_scores(hit_second, reference)}
    assert scores == {"context_hit": 1.0, "hit_at_1": 0.0, "reciprocal_rank": 0.5,
                      "context_precision": 0.5, "evidence_recall": 1.0}
    unanswerable = langsmith_eval.retrieval_scores(hit_second, {"answerable": False, "evidence": []})
    assert all(r["score"] is None for r in unanswerable)

    refusal = langsmith_eval.answer_checks({"answer": "I'm sorry, I don't have that information."}, {"answerable": False})
    assert {r["key"]: r["score"] for r in refusal["results"]}["refusal_correct"] == 1
    wrong = langsmith_eval.answer_checks({"answer": "**Sure!** See https://x.y"}, {"answerable": True, "answer_keywords": ["40"]})
    assert {r["key"]: r["score"] for r in wrong["results"]} == {"refusal_correct": 1, "voice_format": 0, "keywords": 0.0}


async def test_retrieval_experiment_runs_through_aevaluate_offline():
    cases = [case for case in load_cases() if case.answerable][:8]
    now = datetime.now(timezone.utc)
    dataset_id = uuid.uuid4()
    examples = [
        schemas.Example(id=uuid.uuid4(), dataset_id=dataset_id, created_at=now, **langsmith_eval.example_for(case))
        for case in cases
    ]
    rag = RAGPipeline(vector_store=build_sample_store(HashingEmbedder()), sarvam_client=object())
    offline = Client(api_key="lsv2_offline", api_url="http://127.0.0.1:9")
    # The SDK still tries to send target traces; the client points at a closed local port.
    summary = await langsmith_eval.run_experiment("retrieval", rag=rag, data=examples, client=offline,
                                                  upload=False, max_concurrency=2)
    assert summary["examples"] == 8
    assert set(summary["scores"]) == set(langsmith_eval.RETRIEVAL_KEYS)
    assert all(0.0 <= value <= 1.0 for value in summary["scores"].values())
