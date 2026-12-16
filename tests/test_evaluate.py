import json
from pathlib import Path

from conftest import fake_embed

from xivlore.rag.answer import Answer
from xivlore.rag.evaluate import Question, Result, breakdown, load_questions, report, run
from xivlore.rag.index import Index, build_index

QUESTIONS_FILE = Path(__file__).parent.parent / "eval" / "questions.jsonl"
CATEGORIES = {"character", "primal", "place", "event", "faction", "concept"}
EXPANSIONS = {"arr", "hw", "sb", "shb", "ew", "dt"}


def test_load_questions(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps({"id": "a", "question": "Q?", "answer": "A.", "must_mention": ["x"]})
        + "\n\n"
        + json.dumps({"id": "b", "question": "Q?", "answer": "A.",
                      "must_mention": [["y", "z"]], "must_not_mention": ["w"],
                      "source_title": "Gil", "category": "concept", "expansion": "arr"})
        + "\n"
    )
    a, b = load_questions(path)
    assert a.must_mention == (("x",),) and a.must_not_mention == ()
    assert a.source_titles == ()
    assert a.category == "" and a.expansion == ""
    assert b.must_mention == (("y", "z"),) and b.must_not_mention == ("w",)
    assert b.source_titles == ("Gil",)
    assert b.category == "concept" and b.expansion == "arr"


def test_committed_questions_are_tagged_and_unique():
    questions = load_questions(QUESTIONS_FILE)
    ids = [q.id for q in questions]
    assert len(ids) == len(set(ids))
    for q in questions:
        assert q.category in CATEGORIES, f"{q.id}: bad category {q.category!r}"
        assert q.expansion in EXPANSIONS, f"{q.id}: bad expansion {q.expansion!r}"
        assert q.must_mention, f"{q.id}: no must_mention"


def test_committed_questions_do_not_give_themselves_away():
    """A pass keyword in the question's own text would reward mere echoing."""
    for q in load_questions(QUESTIONS_FILE):
        question = q.question.lower().replace("’", "'")
        for group in q.must_mention:
            echoed = [k for k in group if k.lower() in question]
            assert not echoed, f"{q.id}: {echoed} appear in the question itself"


def test_passes_needs_every_group_ignoring_case():
    q = Question("q", "Q?", "A.", (("exarch",), ("crystal",)))
    assert q.passes("The Crystal Exarch leads it.")
    assert not q.passes("The Exarch leads it.")


def test_passes_accepts_any_alternative():
    q = Question("q", "Q?", "A.", (("Dawnservant", "throne"),))
    assert q.passes("She seeks her father's throne.")
    assert q.passes("She would be Dawnservant.")
    assert not q.passes("She seeks a crown.")


def test_passes_rejects_forbidden_words():
    q = Question("q", "Q?", "A.", (("Scion",),), must_not_mention=("Lalafell",))
    assert q.passes("A Miqo'te Scion.")
    assert not q.passes("A Lalafell Scion.")


def test_passes_treats_curly_apostrophe_as_straight():
    assert Question("q", "Q?", "A.", (("G'raha",),)).passes("He is G\u2019raha Tia.")


def test_breakdown_groups_by_category_and_expansion():
    def result(category, expansion, plain, grounded):
        q = Question("q", "Q?", "A.", (("yes",),), category=category, expansion=expansion)
        return Result(q, Answer("yes" if plain else "no"), Answer("yes" if grounded else "no"))

    results = [
        result("character", "arr", True, True),
        result("character", "hw", False, True),
        result("place", "arr", False, False),
    ]
    text = breakdown(results)
    assert "by category:" in text and "by expansion:" in text
    assert "character    no retrieval  1/2  with retrieval  2/2" in text
    assert "place        no retrieval  0/1  with retrieval  0/1" in text
    assert "arr          no retrieval  1/2  with retrieval  1/2" in text
    assert "hw           no retrieval  0/1  with retrieval  1/1" in text


def test_breakdown_is_empty_without_tags():
    q = Question("q", "Q?", "A.", (("yes",),))
    assert breakdown([Result(q, Answer("yes"), Answer("yes"))]) == ""


def test_run_scores_both_modes(dist_dir, tmp_path):
    build_index(dist_dir, tmp_path / "index", embed=fake_embed)

    def chat(messages):
        # Only the grounded prompt carries excerpts, so only it "knows" the answer.
        return "It is currency." if "Excerpts:" in messages[-1]["content"] else "No idea."

    questions = [
        Question("gil", "What is gil?", "Currency.", (("currency",),), source_titles=("Gil",)),
        Question("moogle", "What says kupo?", "A moogle.", (("moogle",),),
                 source_titles=("Nope",)),
    ]
    results = run(questions, Index(tmp_path / "index"), k=1, chat=chat, embed=fake_embed)
    assert [(r.plain_pass, r.grounded_pass, r.retrieved_source) for r in results] == [
        (False, True, True),
        (False, False, False),
    ]
    text = report(results)
    assert "no retrieval 0/2, with retrieval 1/2, source retrieved 1/2" in text
    assert "## gil: What is gil?" in text


def test_run_answers_at_temperature_zero(dist_dir, tmp_path, monkeypatch):
    build_index(dist_dir, tmp_path / "index", embed=fake_embed)
    temperatures = []
    monkeypatch.setattr("xivlore.rag.ollama.chat",
                        lambda messages, **opts: temperatures.append(opts) or "")
    run([Question("q", "Q?", "A.", ())], Index(tmp_path / "index"), embed=fake_embed)
    assert temperatures == [{"temperature": 0}, {"temperature": 0}]
