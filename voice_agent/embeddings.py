"""
Text embeddings for the knowledge base.

The default model, all-MiniLM-L6-v2, runs on ONNX Runtime with *length-aware*
padding: a batch is padded only to its longest input. Chroma's bundled ONNX
function pads every input to 256 tokens, so a ten-token spoken question paid
for 256; here it costs ~2 ms instead of ~30 ms on a laptop CPU, with the same
vectors (max difference 3e-8). No PyTorch is loaded.

Other models (``EMBEDDING_MODEL=...``) use sentence-transformers.

Embedders are plain callables, ``embedder(list_of_texts) -> list_of_vectors``,
so the vector store computes vectors itself and Chroma never has to know which
function made them.
"""

from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from typing import Any

import numpy as np

from voice_agent import config

logger = logging.getLogger(__name__)

ONNX_MODELS = {"all-minilm-l6-v2"}
_MAX_TOKENS = 256
_BATCH = 32


def _short(name: str) -> str:
    return name.strip().lower().removeprefix("sentence-transformers/")


class OnnxMiniLMEmbedder:
    """all-MiniLM-L6-v2 on ONNX Runtime: mean-pooled, L2-normalised, length-aware padding."""

    model_name = "all-MiniLM-L6-v2"
    backend = "onnx"

    def __init__(self, model_dir: str | None = None, threads: int | None = None) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        directory = model_dir or _ensure_onnx_files()
        self._tokenizer = Tokenizer.from_file(os.path.join(directory, "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=_MAX_TOKENS)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")  # noqa: S106 - to the longest in the batch
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = threads or min(4, os.cpu_count() or 1)
        self._session = ort.InferenceSession(
            os.path.join(directory, "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {item.name for item in self._session.get_inputs()}

    def __call__(self, input: list[str]) -> list[np.ndarray]:  # noqa: A002 - Chroma's argument name
        vectors: list[np.ndarray] = []
        for start in range(0, len(input), _BATCH):
            vectors.extend(self._embed(list(input[start:start + _BATCH])))
        return vectors

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        encoded = self._tokenizer.encode_batch(texts)
        ids = np.array([item.ids for item in encoded], dtype=np.int64)
        mask = np.array([item.attention_mask for item in encoded], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feeds["token_type_ids"] = np.zeros_like(ids)
        hidden = self._session.run(None, feeds)[0]
        weights = mask[..., None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
        pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
        return [row.astype(np.float32) for row in pooled]


def _ensure_onnx_files() -> str:
    """The model files, downloaded once into Chroma's cache (~80 MB) if missing."""
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    reference = ONNXMiniLM_L6_V2
    directory = os.path.join(str(reference.DOWNLOAD_PATH), reference.EXTRACTED_FOLDER_NAME)
    if not os.path.exists(os.path.join(directory, "model.onnx")):
        logger.info("Downloading the ONNX embedding model (first start only)…")
        reference()._download_model_if_not_exists()
    return directory


def build_embedder(model_name: str | None = None, backend: str | None = None) -> Any:
    """The embedder for ``model_name``: ONNX where available (``auto``), else sentence-transformers."""
    model_name = model_name or config.EMBEDDING_MODEL
    backend = (backend or config.EMBEDDING_BACKEND).lower()
    if backend in ("auto", "onnx") and _short(model_name) in ONNX_MODELS:
        embedder = OnnxMiniLMEmbedder()
        logger.info("Embedding model loaded: %s (ONNX Runtime, length-aware)", model_name)
        return embedder
    if backend == "onnx":
        logger.warning("No ONNX build for %s; using sentence-transformers.", model_name)
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    embedder = SentenceTransformerEmbeddingFunction(model_name=model_name, device="cpu")
    logger.info("Embedding model loaded: %s (sentence-transformers)", model_name)
    return embedder


class QueryCache:
    """Small LRU of query vectors: callers ask the same questions again and again."""

    def __init__(self, embedder: Any, size: int) -> None:
        self._embedder = embedder
        self._size = max(size, 0)
        self._items: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(text: str) -> str:
        return " ".join(text.lower().split())

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        """Vectors for ``texts``; only the ones not seen recently reach the model, in one batch."""
        keys = [self._key(text) for text in texts]
        found: dict[str, np.ndarray] = {}
        with self._lock:
            for key in keys:
                if key in self._items:
                    self._items.move_to_end(key)
                    found[key] = self._items[key]
        missing = list(dict.fromkeys(key for key in keys if key not in found))
        if missing:
            originals = dict(zip(keys, texts, strict=True))
            for key, vector in zip(missing, self._embedder([originals[key] for key in missing]), strict=True):
                found[key] = np.asarray(vector, dtype=np.float32)
            with self._lock:
                for key in missing:
                    self._items[key] = found[key]
                    self._items.move_to_end(key)
                while len(self._items) > self._size:
                    self._items.popitem(last=False)
        with self._lock:
            self.hits += len(keys) - len(missing)
            self.misses += len(missing)
        return [found[key] for key in keys]
