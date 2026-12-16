import json

import pytest

from xivlore.recall import passes, report, run, summary


def example(question, answer):
    return {"messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ], "chunk_id": "quest/1#0"}


def write(path, examples):
    path.write_text("".join(json.dumps(e) + "\n" for e in examples), encoding="utf-8")


def test_passes_needs_half_the_content_words():
    answer = "Kupo is a moogle from Moghome."
    assert passes("A moogle of Moghome named Kupo.", answer)
    assert passes("Kupo is a moogle, I believe.", answer)  # 2 of 3: kupo, moogle
    assert not passes("Kupo?", answer)
    assert not passes("It is from the area.", answer)  # stopwords are not evidence


def test_passes_ignores_case_and_short_words():
    assert passes("MOOGLE! kupo, Moghome!", "Kupo is a moogle from Moghome.")
    assert not passes("", "Kupo is a moogle.")


def test_run_quizzes_both_sides_bare(tmp_path):
    write(tmp_path / "train.jsonl", [
        example("Who is Kupo?", "Kupo is a moogle."),
        example("What is gil?", "Gil is the currency of Eorzea."),
    ])
    write(tmp_path / "holdout.jsonl", [
        example("Who is Dalamud?", "Dalamud is the red moon."),
    ])
    asked = []

    def chat(messages):
        asked.append(messages)
        question = messages[-1]["content"]
        return "Kupo is a moogle." if "Kupo" in question else "No idea."

    results = run(tmp_path, chat=chat, sample=10)

    assert [ok for *_, ok in results["trained"]] == [True, False]
    assert [ok for *_, ok in results["held-out"]] == [False]
    assert all(m[0]["content"].startswith("You answer questions") for m in asked)
    assert summary(results) == "trained: 1/2 (50%)\nheld-out: 0/1 (0%)"
    assert "### FAIL: Who is Dalamud?" in report(results)


def test_run_samples_deterministically(tmp_path):
    write(tmp_path / "train.jsonl",
          [example(f"Q{n}?", f"Answer{n} words here.") for n in range(50)])
    write(tmp_path / "holdout.jsonl", [example("H?", "Held answer.")])

    first = run(tmp_path, chat=lambda m: "x", sample=5, seed=3)
    again = run(tmp_path, chat=lambda m: "x", sample=5, seed=3)

    assert len(first["trained"]) == 5
    assert [q for q, *_ in first["trained"]] == [q for q, *_ in again["trained"]]


def test_missing_split_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="xivlore sft"):
        run(tmp_path, chat=lambda m: "x")
