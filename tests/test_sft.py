import json

import pytest

from xivlore.rag.answer import PLAIN_SYSTEM
from xivlore.sft import format_pairs


def write_pairs(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def record(chunk_id, *pairs):
    return {"chunk_id": chunk_id, "source_id": "quest/1", "title": "T",
            "category": "quest", "pairs": [
                {"question": q, "answer": a} for q, a in pairs]}


def read_examples(sft_dir):
    return {name: [json.loads(line) for line in
                   (sft_dir / f"{name}.jsonl").read_text().splitlines()]
            for name in ("train", "holdout")}


def test_examples_are_chat_format(tmp_path):
    pairs_path = tmp_path / "pairs.jsonl"
    write_pairs(pairs_path, [record("quest/1#0", ("Who is Kupo?", "A moogle."))])

    counts = format_pairs(pairs_path, tmp_path / "sft", holdout=0)

    examples = read_examples(tmp_path / "sft")
    assert counts == {"dropped": 0, "train_chunks": 1, "train_pairs": 1,
                      "holdout_chunks": 0, "holdout_pairs": 0}
    assert examples["holdout"] == []
    (example,) = examples["train"]
    assert example == {"messages": [
        {"role": "system", "content": PLAIN_SYSTEM},
        {"role": "user", "content": "Who is Kupo?"},
        {"role": "assistant", "content": "A moogle."},
    ], "chunk_id": "quest/1#0"}


def test_vague_pairs_are_dropped_from_either_side(tmp_path):
    pairs_path = tmp_path / "pairs.jsonl"
    write_pairs(pairs_path, [record(
        "quest/1#0",
        ("What does The Speaker of the house say?", "Nothing."),
        ("Who narrates?", "The narrator of the tale is Kupo."),
        ("Who is Kupo?", "A moogle."),
    )])

    counts = format_pairs(pairs_path, tmp_path / "sft", holdout=0)

    assert counts["dropped"] == 2
    (example,) = read_examples(tmp_path / "sft")["train"]
    assert example["messages"][1]["content"] == "Who is Kupo?"


def test_chunk_with_only_vague_or_no_pairs_is_skipped(tmp_path):
    pairs_path = tmp_path / "pairs.jsonl"
    write_pairs(pairs_path, [
        record("quest/1#0"),  # parse failure: recorded with no pairs
        record("quest/2#0", ("What is said in this passage?", "Words.")),
        record("quest/3#0", ("Who is Kupo?", "A moogle.")),
    ])

    counts = format_pairs(pairs_path, tmp_path / "sft", holdout=0.5)

    # Only quest/3#0 is usable; the empty and all-vague chunks must not count.
    assert counts["dropped"] == 1
    assert counts["train_chunks"] + counts["holdout_chunks"] == 1
    assert counts["train_pairs"] + counts["holdout_pairs"] == 1


def test_split_is_by_chunk_and_deterministic(tmp_path):
    pairs_path = tmp_path / "pairs.jsonl"
    write_pairs(pairs_path, [
        record(f"quest/{n}#0", (f"Q{n}a?", "A."), (f"Q{n}b?", "A."))
        for n in range(10)
    ])

    counts = format_pairs(pairs_path, tmp_path / "sft", holdout=0.3, seed=7)
    first = read_examples(tmp_path / "sft")
    format_pairs(pairs_path, tmp_path / "sft", holdout=0.3, seed=7)
    again = read_examples(tmp_path / "sft")

    assert counts["holdout_chunks"] == 3 and counts["holdout_pairs"] == 6
    assert counts["train_chunks"] == 7 and counts["train_pairs"] == 14
    train_chunks = {e["chunk_id"] for e in first["train"]}
    holdout_chunks = {e["chunk_id"] for e in first["holdout"]}
    assert not train_chunks & holdout_chunks
    assert first == again


def test_missing_pairs_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="xivlore qa"):
        format_pairs(tmp_path / "missing.jsonl", tmp_path / "sft")


def test_holdout_fraction_must_leave_training_data(tmp_path):
    pairs_path = tmp_path / "pairs.jsonl"
    write_pairs(pairs_path, [record("quest/1#0", ("Who is Kupo?", "A moogle."))])
    with pytest.raises(ValueError, match="holdout"):
        format_pairs(pairs_path, tmp_path / "sft", holdout=1.0)
