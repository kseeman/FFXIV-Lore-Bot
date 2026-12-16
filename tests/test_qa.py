import json

from xivlore.qa import generate, parse_pairs


def test_parse_pairs_tolerates_fences_and_prose():
    plain = '[{"q": "What is gil?", "a": "Currency."}]'
    expected = [{"question": "What is gil?", "answer": "Currency."}]
    assert parse_pairs(plain) == expected
    assert parse_pairs(f"```json\n{plain}\n```") == expected
    assert parse_pairs(f"Here you go:\n{plain}\nEnjoy!") == expected


def test_parse_pairs_drops_bad_items():
    reply = '[{"q": "Empty?", "a": " "}, {"q": "Ok?", "a": "Yes."}, 3, ["q", "a"]]'
    assert parse_pairs(reply) == [{"question": "Ok?", "answer": "Yes."}]


def test_parse_pairs_rejects_what_is_not_a_json_array():
    assert parse_pairs("no array here") is None
    assert parse_pairs("[not json]") is None
    assert parse_pairs('{"q": "Who?", "a": "Gil."}') is None
    assert parse_pairs('"[]" quoted prose ]') is None


def test_generate_writes_one_record_per_passage(dist_dir, tmp_path):
    path = tmp_path / "qa" / "pairs.jsonl"
    stats = generate(dist_dir, path, chat=lambda messages: '[{"q": "Q?", "a": "A."}]')
    assert stats == {"passages": 3, "pairs": 3, "failures": 0, "skipped": 0}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert {r["chunk_id"] for r in rows} == {
        "quest/X#0", "TripleTriadCard/1/Description", "Item/1/Description"}
    assert all(r["pairs"] == [{"question": "Q?", "answer": "A."}] for r in rows)


def test_generate_sends_the_passage_to_the_model(dist_dir, tmp_path):
    prompts = []

    def chat(messages):
        prompts.append(messages)
        return "[]"

    generate(dist_dir, tmp_path / "pairs.jsonl", chat=chat, limit=1)
    (messages,) = prompts
    assert messages[0]["role"] == "system" and "JSON array" in messages[0]["content"]
    assert messages[1]["role"] == "user" and messages[1]["content"]


def test_generate_resumes_and_records_failures(dist_dir, tmp_path):
    path = tmp_path / "pairs.jsonl"
    replies = iter(["gibberish", '[{"q": "Q?", "a": "A."}]'])
    stats = generate(dist_dir, path, chat=lambda m: next(replies), limit=2)
    assert stats == {"passages": 2, "pairs": 1, "failures": 1, "skipped": 0}

    # A rerun skips recorded passages, unparsed ones included, and drops a
    # partial trailing line left by an interrupted write.
    path.write_text(path.read_text() + '{"chunk_id": "qu')
    stats = generate(dist_dir, path, chat=lambda m: '[{"q": "R?", "a": "B."}]')
    assert stats == {"passages": 1, "pairs": 1, "failures": 0, "skipped": 2}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 3 and len({r["chunk_id"] for r in rows}) == 3
