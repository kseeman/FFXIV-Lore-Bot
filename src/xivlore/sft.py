"""Turn generated question/answer pairs into chat-format fine-tuning data.

Each pair from ``xivlore qa`` becomes one training example in the conversational
JSONL format that supervised fine-tuning trainers accept: a ``messages`` list of
system, user, and assistant turns. The system message is the same one the plain
(no-retrieval) path uses at inference, so the fine-tuned model is trained in
exactly the setting the eval measures.

Examples are split into a training file and a holdout file **by passage**, never
by pair: all pairs from one chunk land on the same side, chosen by a seeded
shuffle of the chunks. That keeps the holdout honest — a model cannot have seen
a held-out passage through a sibling pair — and each example carries its
``chunk_id`` so eval questions can later be scored as trained-on versus held out.

Pairs that slipped past the generator's ban on vague referents ("the speaker",
"this passage", ...) are dropped: they only make sense next to a passage the
fine-tuned model will not be shown.

The examples quote game text, so the output belongs under ``.cache/``, outside
both git and the ``dist/`` folder that ``push`` uploads.
"""

import json
import random
from pathlib import Path

from xivlore.rag.answer import PLAIN_SYSTEM

# The referents the qa prompt forbids; a pair using one anyway is unanswerable
# without the passage in front of you, so it is dropped.
VAGUE = ("this passage", "the passage", "this text", "the text",
         "this excerpt", "the excerpt", "the speaker", "the narrator")


def format_pairs(
    pairs_path: Path,
    sft_dir: Path,
    holdout: float = 0.1,
    seed: int = 0,
) -> dict:
    """Write ``train.jsonl`` and ``holdout.jsonl`` under ``sft_dir``; return counts.

    ``holdout`` is the fraction of passages (not pairs) held out, rounded down.
    """
    if not 0 <= holdout < 1:
        raise ValueError(f"holdout must be at least 0 and below 1, not {holdout}")
    if not pairs_path.exists():
        raise FileNotFoundError(f"no pairs in {pairs_path}; run `xivlore qa` first")
    records, dropped = [], 0
    for line in pairs_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        pairs = [p for p in record["pairs"] if not _vague(p)]
        dropped += len(record["pairs"]) - len(pairs)
        if pairs:
            records.append((record["chunk_id"], pairs))

    random.Random(seed).shuffle(records)
    cut = int(len(records) * holdout)
    splits = {"holdout.jsonl": records[:cut], "train.jsonl": records[cut:]}

    sft_dir.mkdir(parents=True, exist_ok=True)
    counts = {"dropped": dropped}
    for name, split in splits.items():
        with (sft_dir / name).open("w", encoding="utf-8") as out:
            for chunk_id, pairs in split:
                for pair in pairs:
                    out.write(json.dumps(_example(chunk_id, pair), ensure_ascii=False) + "\n")
        side = name.removesuffix(".jsonl")
        counts[f"{side}_chunks"] = len(split)
        counts[f"{side}_pairs"] = sum(len(pairs) for _, pairs in split)
    return counts


def _example(chunk_id: str, pair: dict) -> dict:
    """One chat-format training example; ``chunk_id`` traces it to its passage."""
    return {
        "messages": [
            {"role": "system", "content": PLAIN_SYSTEM},
            {"role": "user", "content": pair["question"]},
            {"role": "assistant", "content": pair["answer"]},
        ],
        "chunk_id": chunk_id,
    }


def _vague(pair: dict) -> bool:
    text = f"{pair['question']} {pair['answer']}".lower()
    return any(referent in text for referent in VAGUE)
