import json

import pytest

from xivlore.digest import generate, unsupported_names, write_config
from xivlore.rag.chunks import chunk_corpus
from xivlore.rag.ollama import OllamaError

SOURCE = "The Darkest Night\n\nArdbert: We five have failed. Kupo nuts for all."


def test_unsupported_names_catches_inventions_only():
    assert unsupported_names("Ardbert and Nyelbert failed.", SOURCE) == {"Nyelbert"}
    assert unsupported_names("He ate Ardbert's five kupo nuts.", SOURCE) == set()
    assert unsupported_names("Someone wept over the Darkest Night. Later, all slept.",
                             SOURCE) == set()  # sentence openers are prose, not names


def test_unsupported_names_accepts_plural_and_possessive_forms():
    assert unsupported_names("He saw many Kupos gather at the Night's end.", SOURCE) == set()


def test_generate_keeps_faithful_digests_and_rejects_inventions(dist_dir, tmp_path):
    out = tmp_path / "digests.jsonl"
    stats = generate(dist_dir, out, chat=lambda m: "Someone said hi.")
    assert stats == {"transcripts": 1, "kept": 1, "rejected": 0, "skipped": 0}

    out2 = tmp_path / "digests2.jsonl"
    stats = generate(dist_dir, out2, chat=lambda m: "He met Zenos there.")
    record = json.loads(out2.read_text())
    assert stats["rejected"] == 1 and record["digest"] is None
    assert record["invented"] == ["Zenos"]


def test_generate_resumes_past_recorded_transcripts(dist_dir, tmp_path):
    out = tmp_path / "digests.jsonl"
    generate(dist_dir, out, chat=lambda m: "Someone said hi.")
    stats = generate(dist_dir, out, chat=lambda m: pytest.fail("should not re-ask"))
    assert stats == {"transcripts": 0, "kept": 0, "rejected": 0, "skipped": 1}


def test_generate_halves_the_input_on_context_overflow(dist_dir, tmp_path):
    inputs = []

    def overflowing(messages):
        inputs.append(messages[1]["content"])
        if len(inputs) < 3:
            raise OllamaError("/api/chat: 400 the prompt is longer than...")
        return "Someone said hi."

    stats = generate(dist_dir, tmp_path / "digests.jsonl", chat=overflowing)
    assert stats["kept"] == 1 and len(inputs) == 3


def test_generate_raises_when_every_cap_fails(dist_dir, tmp_path):
    def down(messages):
        raise OllamaError("cannot reach Ollama")

    with pytest.raises(OllamaError, match="cannot reach"):
        generate(dist_dir, tmp_path / "digests.jsonl", chat=down)


def test_write_config_adds_digests_to_corpus_and_manifest(dist_dir, tmp_path):
    digests = tmp_path / "digests.jsonl"
    generate(dist_dir, digests, chat=lambda m: "Someone said hi.")

    count = write_config(digests, dist_dir)

    assert count == 1
    manifest = json.loads((dist_dir / "manifest.json").read_text())
    assert manifest["configs"]["digests"]["rows"] == 1
    assert manifest["built_at"] != "2026-10-11T15:50:59+00:00"  # index now stale
    digest_chunks = [c for c in chunk_corpus(dist_dir) if c.category == "digest"]
    (chunk,) = digest_chunks
    assert chunk.id == "digest/quest/X" and chunk.source_id == "quest/X"
    assert chunk.title == "T (digest)" and "Someone said hi." in chunk.text


def test_write_config_skips_rejected_digests(dist_dir, tmp_path):
    digests = tmp_path / "digests.jsonl"
    generate(dist_dir, digests, chat=lambda m: "He met Zenos there.")
    assert write_config(digests, dist_dir) == 0

    with pytest.raises(FileNotFoundError, match="xivlore digest"):
        write_config(tmp_path / "missing.jsonl", dist_dir)
