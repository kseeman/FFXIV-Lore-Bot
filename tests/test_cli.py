"""The CLI layer: each subcommand wires arguments through and formats results.

The work happens in the modules the handlers import at call time, so these
tests monkeypatch those modules and assert the handler's own contribution:
exit codes, error reporting on stderr, and the printed summaries.
"""

from types import SimpleNamespace

import pytest

from xivlore.cli import main, positive_int
from xivlore.rag.answer import Answer
from xivlore.rag.chunks import Chunk
from xivlore.rag.ollama import OllamaError


def chunk(cid="quest/1#0", title="A Quest"):
    return Chunk(id=cid, source_id=cid.split("#")[0], title=title,
                 category="quest", text="Kupo: Hello, kupo!")


def test_positive_int_rejects_zero_and_junk():
    assert positive_int("3") == 3
    for bad in ("0", "-1", "x"):
        with pytest.raises(Exception, match="positive integer"):
            positive_int(bad)


def test_fetch_prints_the_snapshot_and_reports_errors(monkeypatch, capsys):
    snap = SimpleNamespace(commit="abcdef1234567890", commit_date="2026-12-01",
                           game_version="7.58")
    monkeypatch.setattr("xivlore.sources.datamining.snapshot.fetch",
                        lambda cache, ref: snap)
    assert main(["fetch"]) == 0
    assert "abcdef12" in capsys.readouterr().out

    def boom(cache, ref):
        raise RuntimeError("no network")
    monkeypatch.setattr("xivlore.sources.datamining.snapshot.fetch", boom)
    assert main(["fetch"]) == 1
    assert "no network" in capsys.readouterr().err


def test_build_prints_per_config_rows(monkeypatch, capsys):
    monkeypatch.setattr("xivlore.sources.datamining.snapshot.open_snapshot",
                        lambda cache: "snap")
    monkeypatch.setattr("xivlore.build.build", lambda snap, out: {
        "configs": {"dialogue": {"rows": 1234, "characters": 56789}}})
    assert main(["build"]) == 0
    out = capsys.readouterr().out
    assert "dialogue" in out and "1,234" in out


def test_push_prints_the_url_and_refuses_public_repos(monkeypatch, capsys):
    from xivlore.hub import NotPrivateError

    monkeypatch.setattr("xivlore.hub.push", lambda out, repo: "https://hf.co/x")
    assert main(["push", "me/lore"]) == 0
    assert "https://hf.co/x" in capsys.readouterr().out

    def refuse(out, repo):
        raise NotPrivateError("repo is public")
    monkeypatch.setattr("xivlore.hub.push", refuse)
    assert main(["push", "me/lore"]) == 1
    assert "repo is public" in capsys.readouterr().err


def test_pull_reports_what_build_arrived(monkeypatch, capsys):
    monkeypatch.setattr("xivlore.hub.pull", lambda out, repo: {
        "source": {"commit": "abcdef1234567890", "game_version": "7.58"}})
    assert main(["pull", "me/lore"]) == 0
    out = capsys.readouterr().out
    assert "me/lore" in out and "abcdef12" in out and "7.58" in out


def test_index_reports_progress_and_ollama_errors(monkeypatch, capsys):
    def fake_build(out, index_dir, progress):
        progress(1, 2)
        return {"chunks": 2}
    monkeypatch.setattr("xivlore.rag.index.build_index", fake_build)
    assert main(["index"]) == 0
    captured = capsys.readouterr()
    assert "indexed 2 passages" in captured.out
    assert "embedded 1/2" in captured.err

    def down(out, index_dir, progress):
        raise OllamaError("ollama is not running")
    monkeypatch.setattr("xivlore.rag.index.build_index", down)
    assert main(["index"]) == 1
    assert "ollama is not running" in capsys.readouterr().err


def test_ask_without_rag_skips_the_index(monkeypatch, capsys):
    monkeypatch.setattr("xivlore.rag.answer.ask",
                        lambda q, index, **kw: Answer("From the weights."))
    assert main(["ask", "Who is Kupo?", "--no-rag"]) == 0
    out = capsys.readouterr().out
    assert "From the weights." in out and "Sources" not in out


def test_ask_prints_answer_sources_and_context(monkeypatch, capsys, tmp_path):
    class FakeIndex:
        def __init__(self, index_dir):
            pass

        def is_stale(self, out):
            return True

    monkeypatch.setattr("xivlore.rag.index.Index", FakeIndex)
    monkeypatch.setattr(
        "xivlore.rag.answer.ask",
        lambda q, index, **kw: Answer("Kupo lives in Moghome. [1]",
                                      [(chunk(), 0.9)]))
    (tmp_path / "manifest.json").write_text("{}")

    code = main(["ask", "Who is Kupo?", "--show-context",
                 "--out", str(tmp_path), "--index", str(tmp_path)])

    assert code == 0
    captured = capsys.readouterr()
    assert "Kupo lives in Moghome. [1]" in captured.out
    assert "[1] A Quest (quest/1)" in captured.out  # sources listing
    assert "Kupo: Hello, kupo!" in captured.out  # --show-context
    assert "changed since indexing" in captured.err  # staleness warning


def test_ask_fails_cleanly_without_an_index(monkeypatch, capsys, tmp_path):
    assert main(["ask", "Who is Kupo?", "--index", str(tmp_path / "missing")]) == 1
    assert "xivlore index" in capsys.readouterr().err


def test_ask_reports_a_dead_ollama(monkeypatch, capsys):
    def down(q, index, **kw):
        raise OllamaError("connection refused")
    monkeypatch.setattr("xivlore.rag.answer.ask", down)
    assert main(["ask", "Who is Kupo?", "--no-rag"]) == 1
    assert "connection refused" in capsys.readouterr().err


def test_serve_hands_the_app_to_uvicorn(monkeypatch):
    served = {}
    monkeypatch.setattr("xivlore.server.create_app",
                        lambda index, out, chat_model: "the-app")
    monkeypatch.setattr("uvicorn.run",
                        lambda app, host, port: served.update(app=app, host=host,
                                                              port=port))
    assert main(["serve", "--port", "9000"]) == 0
    assert served == {"app": "the-app", "host": "127.0.0.1", "port": 9000}


def test_serve_fails_cleanly_without_an_index(monkeypatch, capsys):
    def missing(index, out, chat_model):
        raise FileNotFoundError("no index")
    monkeypatch.setattr("xivlore.server.create_app", missing)
    assert main(["serve"]) == 1
    assert "no index" in capsys.readouterr().err


def test_qa_prints_generation_counts(monkeypatch, capsys):
    monkeypatch.setattr("xivlore.qa.generate",
                        lambda out, pairs, limit, seed, progress: {
                            "passages": 2, "pairs": 5, "failures": 1, "skipped": 3})
    assert main(["qa", "--limit", "2"]) == 0
    assert "2 passages: 5 pairs (1 unparsed, 3 already done)" in capsys.readouterr().out

    def no_build(out, pairs, limit, seed, progress):
        raise FileNotFoundError("run `xivlore build` first")
    monkeypatch.setattr("xivlore.qa.generate", no_build)
    assert main(["qa"]) == 1
    assert "xivlore build" in capsys.readouterr().err


def test_refusals_prints_counts_from_both_steps(monkeypatch, capsys):
    monkeypatch.setattr("xivlore.rag.index.Index", lambda index_dir: "the-index")
    monkeypatch.setattr("xivlore.refusals.corpus_answerable",
                        lambda index: lambda q: False)
    monkeypatch.setattr("xivlore.refusals.generate",
                        lambda out, path, answerable, limit, seed, progress: {
                            "passages": 4, "pairs": 9, "dropped": 2,
                            "failures": 0, "skipped": 1})
    monkeypatch.setattr("xivlore.refusals.format_refusals",
                        lambda src, dst: 9)
    assert main(["refusals"]) == 0
    out = capsys.readouterr().out
    assert "9 refusal pairs (2 likely answerable dropped" in out
    assert "9 training examples" in out


def test_refusals_fails_cleanly_without_an_index(capsys, tmp_path):
    assert main(["refusals", "--index", str(tmp_path / "missing")]) == 1
    assert "xivlore index" in capsys.readouterr().err


def test_sft_prints_the_split_and_rejects_bad_holdout(monkeypatch, capsys):
    monkeypatch.setattr("xivlore.sft.format_pairs",
                        lambda pairs, sft, holdout, seed: {
                            "train_pairs": 90, "train_chunks": 9,
                            "holdout_pairs": 10, "holdout_chunks": 1, "dropped": 2})
    assert main(["sft"]) == 0
    assert "train 90 pairs from 9 passages" in capsys.readouterr().out

    def bad(pairs, sft, holdout, seed):
        raise ValueError("holdout must be in [0, 1)")
    monkeypatch.setattr("xivlore.sft.format_pairs", bad)
    assert main(["sft", "--holdout", "1.5"]) == 1
    assert "holdout" in capsys.readouterr().err


def test_recall_writes_a_report_named_for_the_model(monkeypatch, capsys, tmp_path):
    results = {"trained": [("q", "a", "r", True)]}
    monkeypatch.setattr("xivlore.recall.run",
                        lambda sft, sample, seed, chat, progress: results)
    monkeypatch.setattr("xivlore.recall.summary", lambda r: "trained: 1/1 (100%)")
    monkeypatch.setattr("xivlore.recall.report", lambda r: "# report")

    code = main(["recall", "--chat-model", "me/tuned:v3",
                 "--reports", str(tmp_path)])

    assert code == 0
    assert "trained: 1/1 (100%)" in capsys.readouterr().out
    written = list(tmp_path.glob("*-recall-me-tuned-v3.md"))  # slug, not raw name
    assert len(written) == 1 and written[0].read_text() == "# report"


def test_recall_fails_cleanly_without_the_split(monkeypatch, capsys, tmp_path):
    assert main(["recall", "--sft", str(tmp_path)]) == 1
    assert "xivlore sft" in capsys.readouterr().err


def test_eval_prints_rows_and_writes_the_report(monkeypatch, capsys, tmp_path):
    result = SimpleNamespace(question=SimpleNamespace(id="kupo-home"),
                             plain_pass=False, grounded_pass=True)
    monkeypatch.setattr("xivlore.rag.index.Index", lambda index_dir: "the-index")
    monkeypatch.setattr("xivlore.rag.evaluate.load_questions", lambda path: ["q"])
    monkeypatch.setattr("xivlore.rag.evaluate.run",
                        lambda qs, index, k, search, rerank, chat: [result])
    monkeypatch.setattr("xivlore.rag.evaluate.summary",
                        lambda rs: "no retrieval 0/1, with retrieval 1/1")
    monkeypatch.setattr("xivlore.rag.evaluate.report", lambda rs: "# eval")

    code = main(["eval", "--reports", str(tmp_path)])

    assert code == 0
    out = capsys.readouterr().out
    assert "kupo-home" in out and "no retrieval FAIL  with retrieval pass" in out
    assert "no retrieval 0/1, with retrieval 1/1" in out
    written = list(tmp_path.glob("*-hybrid-*.md"))
    assert len(written) == 1 and written[0].read_text() == "# eval"


def test_eval_fails_cleanly_without_an_index(capsys, tmp_path):
    assert main(["eval", "--index", str(tmp_path / "missing")]) == 1
    assert "xivlore index" in capsys.readouterr().err


class FakeReranker:
    def __init__(self, model_id=None):
        pass

    def scores(self, question, texts):
        return [0.0] * len(texts)


def test_ask_with_rerank_builds_the_reranker(monkeypatch, capsys, tmp_path):
    passed = {}
    monkeypatch.setattr("xivlore.rag.rerank.Reranker", FakeReranker)
    monkeypatch.setattr("xivlore.rag.index.Index", lambda index_dir: "the-index")

    def fake_ask(q, index, *, rerank=None, **kw):
        passed["rerank"] = rerank
        return Answer("Grounded.")
    monkeypatch.setattr("xivlore.rag.answer.ask", fake_ask)

    assert main(["ask", "Who is Kupo?", "--out", str(tmp_path)]) == 0
    assert callable(passed["rerank"])  # on by default (ADR 0010)

    assert main(["ask", "Who is Kupo?", "--no-rerank", "--out", str(tmp_path)]) == 0
    assert passed["rerank"] is None


def test_eval_with_rerank_names_the_report_for_it(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr("xivlore.rag.rerank.Reranker", FakeReranker)
    monkeypatch.setattr("xivlore.rag.index.Index", lambda index_dir: "the-index")
    monkeypatch.setattr("xivlore.rag.evaluate.load_questions", lambda path: [])
    monkeypatch.setattr("xivlore.rag.evaluate.run",
                        lambda qs, index, k, search, rerank, chat: [])
    monkeypatch.setattr("xivlore.rag.evaluate.summary", lambda rs: "0/0")
    monkeypatch.setattr("xivlore.rag.evaluate.report", lambda rs: "# eval")

    assert main(["eval", "--rerank", "--reports", str(tmp_path)]) == 0
    assert len(list(tmp_path.glob("*-hybrid-rerank-*.md"))) == 1
