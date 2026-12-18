"""Rerank retrieved passages with a cross-encoder: retrieval's second stage.

First-stage search scores question and passage separately — an embedding each,
or BM25 term weights — so it can sweep 71K passages, but it never reads them
together. A cross-encoder does: one forward pass per (question, passage) pair,
attention across both, a single relevance score out. Far too slow for the whole
corpus, cheap for the top of a candidate list; so the pipeline becomes
retrieve ``RERANK_DEPTH`` candidates, cross-encode them, keep the best ``k``.

The model is a 278M-parameter cross-encoder in ONNX, which scores 50 pairs
in under a second on CPU — deliberately not the GPU, which belongs
to the chat model and the embedder. It downloads once from Hugging Face into
the usual hub cache. Like the Ollama client, this module is a thin wrapper
around an external model and is exercised by the eval rather than unit tests;
everything that consumes it takes an injectable scoring function instead.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

# Scores passage texts against a question, higher meaning more relevant.
Rerank = Callable[[str, list[str]], list[float]]

# Chosen by the eval: jina v2 reached 77/97 grounded where MS MARCO MiniLM
# scored 69 and no reranking 75 — web-search relevance alone does not
# transfer to game text, but the stronger multilingual model earns its 0.6s.
RERANK_MODEL = "jinaai/jina-reranker-v2-base-multilingual"
# How many first-stage candidates the cross-encoder reads.
RERANK_DEPTH = 50
# Pairs per ONNX run: bounds padding waste and peak memory, not quality.
BATCH = 16


class Reranker:
    def __init__(self, model_id: str = RERANK_MODEL):
        import onnxruntime  # imported here so the module stays cheap to import
        from tokenizers import Padding, Tokenizer, Truncation

        path = Path(snapshot_download(
            model_id, allow_patterns=["onnx/model.onnx", "tokenizer.json"]))
        self.session = onnxruntime.InferenceSession(
            path / "onnx" / "model.onnx", providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.session.get_inputs()]
        tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        tokenizer.truncation = Truncation(max_length=512)
        tokenizer.padding = Padding()  # to the longest in each batch
        self.tokenizer = tokenizer.compile()

    def scores(self, question: str, texts: list[str]) -> list[float]:
        """One relevance logit per text, higher meaning more relevant."""
        out: list[float] = []
        for start in range(0, len(texts), BATCH):
            batch = self.tokenizer.encode_batch(
                [(question, t) for t in texts[start:start + BATCH]])
            feed = {"input_ids": [e.ids for e in batch],
                    "attention_mask": [e.attention_mask for e in batch],
                    "token_type_ids": [e.type_ids for e in batch]}
            (logits,) = self.session.run(None, {
                name: np.asarray(feed[name], dtype=np.int64)
                for name in self.inputs})
            out.extend(float(x) for x in logits[:, 0])
        return out
