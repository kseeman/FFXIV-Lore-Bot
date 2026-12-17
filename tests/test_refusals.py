import json

import pytest

from xivlore.refusals import (REFUSALS, corpus_answerable, format_refusals,
                              generate, parse_questions)


class FakeChunk:
    def __init__(self, text):
        self.text = text


class FakeIndex:
    def __init__(self, top_text):
        self.top_text = top_text

    def search(self, question, k, mode):
        assert mode == "keyword"
        return [(FakeChunk(self.top_text), 1.0)] if self.top_text else []


def test_parse_questions_tolerates_prose_and_junk():
    reply = 'Sure! ["What is Kupo\'s favourite food?", "", 7, "When is Moghome\'s founding day?"]'
    assert parse_questions(reply) == [
        "What is Kupo's favourite food?",
        "When is Moghome's founding day?",
    ]
    assert parse_questions("no array here") is None


def test_generate_pairs_questions_with_rotating_refusals(tmp_path, monkeypatch):
    chunks = [make_chunk("quest/1#0"), make_chunk("quest/2#0")]
    monkeypatch.setattr("xivlore.refusals.chunk_corpus", lambda d: list(chunks))
    out = tmp_path / "refusals.jsonl"

    stats = generate(tmp_path, out,
                     chat=lambda m: '["Q one?", "Q two?"]', limit=0, seed=0)

    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert stats["pairs"] == 4 and len(records) == 2
    answers = [p["answer"] for r in records for p in r["pairs"]]
    assert answers == list(REFUSALS[:4])  # rotation, not repetition
    assert all(a in REFUSALS for a in answers)


def test_generate_drops_answerable_questions_and_resumes(tmp_path, monkeypatch):
    chunks = [make_chunk("quest/1#0"), make_chunk("quest/2#0")]
    monkeypatch.setattr("xivlore.refusals.chunk_corpus", lambda d: list(chunks))
    out = tmp_path / "refusals.jsonl"
    generate(tmp_path, out, chat=lambda m: '["Seen question?"]',
             answerable=lambda q: True, limit=1, seed=0)

    stats = generate(tmp_path, out, chat=lambda m: '["New question?"]',
                     answerable=lambda q: False, limit=0, seed=0)

    first = json.loads(out.read_text().splitlines()[0])
    assert first["pairs"] == []  # vetted away
    assert stats["skipped"] == 1 and stats["pairs"] == 1


def test_corpus_answerable_measures_keyword_overlap():
    covered = FakeIndex("Kupo the moogle lives in Moghome and loves kupo nuts.")
    vet = corpus_answerable(covered)
    assert vet("What does Kupo the moogle love in Moghome?")
    assert not vet("What is the name of Kupo's childhood rival in Sharlayan?")
    assert not corpus_answerable(FakeIndex(None))("Who is Kupo of Moghome?")


def test_format_refusals_writes_chat_examples(tmp_path):
    src = tmp_path / "refusals.jsonl"
    src.write_text(json.dumps({"chunk_id": "quest/1#0", "pairs": [
        {"question": "Q?", "answer": REFUSALS[0]}]}) + "\n")
    dst = tmp_path / "sft" / "refusals.jsonl"

    assert format_refusals(src, dst) == 1
    example = json.loads(dst.read_text())
    assert [m["role"] for m in example["messages"]] == ["system", "user", "assistant"]
    assert example["messages"][2]["content"] == REFUSALS[0]
    assert example["chunk_id"] == "quest/1#0"

    with pytest.raises(FileNotFoundError, match="xivlore refusals"):
        format_refusals(tmp_path / "missing.jsonl", dst)


def make_chunk(chunk_id):
    from xivlore.rag.chunks import Chunk
    return Chunk(id=chunk_id, source_id=chunk_id.split("#")[0],
                 title="T", category="quest", text="Kupo: Hello, kupo!")
