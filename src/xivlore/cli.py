"""xivlore: fetch game text, build the lore corpus, publish it, and ask it questions."""

import argparse
import sys
from functools import partial
from pathlib import Path

from xivlore.rag import DEFAULT_SEARCH, SEARCH_MODES
from xivlore.rag.ollama import CHAT_MODEL
from xivlore.rag.rerank import RERANK_MODEL
from xivlore.sources.datamining import snapshot

DEFAULT_CACHE = Path(".cache/ffxiv-datamining")
DEFAULT_OUT = Path("dist")
DEFAULT_INDEX = Path(".cache/index")
DEFAULT_QUESTIONS = Path("eval/questions.jsonl")
DEFAULT_REPORTS = Path(".cache/eval")
DEFAULT_PAIRS = Path(".cache/qa/pairs.jsonl")
DEFAULT_REFUSALS = Path(".cache/qa/refusals.jsonl")
DEFAULT_DIGESTS = Path(".cache/qa/digests.jsonl")
DEFAULT_ARCS = Path(".cache/qa/arcs.jsonl")
DEFAULT_SFT = Path(".cache/sft")


def positive_int(value: str) -> int:
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, not {value!r}")
    return int(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="xivlore", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download or update the ffxiv-datamining CSVs")
    fetch.add_argument("--ref", default="master", help="branch, tag, or full commit SHA")
    fetch.add_argument("--cache", type=Path, default=DEFAULT_CACHE)

    build = commands.add_parser("build", help="extract the corpus into Parquet configs")
    build.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    build.add_argument("--out", type=Path, default=DEFAULT_OUT)

    push = commands.add_parser("push", help="upload a build to a private HF dataset")
    push.add_argument("repo_id", help="e.g. your-username/ffxiv-lore")
    push.add_argument("--out", type=Path, default=DEFAULT_OUT)

    pull = commands.add_parser(
        "pull", help="download a pushed build instead of rebuilding it")
    pull.add_argument("repo_id", help="e.g. your-username/ffxiv-lore")
    pull.add_argument("--out", type=Path, default=DEFAULT_OUT)

    index = commands.add_parser("index", help="embed a build for retrieval with Ollama")
    index.add_argument("--out", type=Path, default=DEFAULT_OUT)
    index.add_argument("--index", type=Path, default=DEFAULT_INDEX)

    ask = commands.add_parser("ask", help="answer a lore question with the local model")
    ask.add_argument("question")
    ask.add_argument("-k", type=positive_int, default=8, help="passages to retrieve")
    ask.add_argument("--no-rag", action="store_true", help="ask the model without retrieval")
    ask.add_argument("--search", choices=SEARCH_MODES, default=DEFAULT_SEARCH)
    ask.add_argument("--rerank", default=True, action=argparse.BooleanOptionalAction,
                     help="cross-encode the candidates before answering (ADR 0010)")
    ask.add_argument("--rerank-model", default=RERANK_MODEL,
                     help="HF repo of the ONNX cross-encoder")
    ask.add_argument("--show-context", action="store_true", help="print retrieved passages")
    ask.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ask.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ask.add_argument("--chat-model", default=CHAT_MODEL,
                     help="Ollama model that answers (e.g. a fine-tuned one)")

    serve = commands.add_parser("serve", help="serve lore answers over HTTP")
    serve.add_argument("--host", default="127.0.0.1",
                       help="bind address (default local-only: the text is not"
                            " licensed for public serving)")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--out", type=Path, default=DEFAULT_OUT)
    serve.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    serve.add_argument("--chat-model", default=CHAT_MODEL,
                       help="Ollama model that answers (e.g. a fine-tuned one)")

    qa = commands.add_parser(
        "qa", help="write question/answer training pairs with the local model")
    qa.add_argument("--out", type=Path, default=DEFAULT_OUT)
    qa.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    qa.add_argument("--limit", type=positive_int, default=0,
                    help="write pairs for only this many passages (default: all)")
    qa.add_argument("--seed", type=int, default=0,
                    help="shuffle seed choosing which passages come first")

    digest = commands.add_parser(
        "digest", help="distill each transcript into a lore digest in the corpus")
    digest.add_argument("--out", type=Path, default=DEFAULT_OUT)
    digest.add_argument("--digests", type=Path, default=DEFAULT_DIGESTS)
    digest.add_argument("--limit", type=positive_int, default=0,
                        help="digest only this many transcripts (default: all)")
    digest.add_argument("--seed", type=int, default=0,
                        help="shuffle seed choosing which transcripts come first")
    digest.add_argument("--chat-model", default=CHAT_MODEL,
                        help="Ollama model that writes the digests")

    arcs = commands.add_parser(
        "arcs", help="distill questline stretches of digests into arc digests")
    arcs.add_argument("--out", type=Path, default=DEFAULT_OUT)
    arcs.add_argument("--digests", type=Path, default=DEFAULT_DIGESTS)
    arcs.add_argument("--arcs", type=Path, default=DEFAULT_ARCS)
    arcs.add_argument("--window", type=positive_int, default=16,
                      help="quests per arc digest (default: 16)")
    arcs.add_argument("--chat-model", default=CHAT_MODEL,
                      help="Ollama model that writes the arc digests")

    sft = commands.add_parser(
        "sft", help="format qa pairs as chat-style fine-tuning data")
    sft.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    sft.add_argument("--sft", type=Path, default=DEFAULT_SFT)
    sft.add_argument("--holdout", type=float, default=0.1,
                     help="fraction of passages held out of training (default: 0.1)")
    sft.add_argument("--seed", type=int, default=0,
                     help="shuffle seed choosing which passages are held out")

    refusals = commands.add_parser(
        "refusals", help="write refusal training pairs the game text cannot answer")
    refusals.add_argument("--out", type=Path, default=DEFAULT_OUT)
    refusals.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    refusals.add_argument("--refusals", type=Path, default=DEFAULT_REFUSALS)
    refusals.add_argument("--sft", type=Path, default=DEFAULT_SFT)
    refusals.add_argument("--limit", type=positive_int, default=1000,
                          help="passages to question (default: 1000)")
    refusals.add_argument("--seed", type=int, default=1,
                          help="shuffle seed choosing which passages are sampled")

    recall = commands.add_parser(
        "recall", help="measure trained-on vs held-out recall of a tuned model")
    recall.add_argument("--sft", type=Path, default=DEFAULT_SFT)
    recall.add_argument("--sample", type=positive_int, default=200,
                        help="questions per side (default: 200)")
    recall.add_argument("--seed", type=int, default=0)
    recall.add_argument("--chat-model", default=CHAT_MODEL,
                        help="the fine-tuned Ollama model to quiz")
    recall.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)

    evaluate = commands.add_parser("eval", help="score answers with and without retrieval")
    evaluate.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    evaluate.add_argument("-k", type=positive_int, default=8, help="passages to retrieve")
    evaluate.add_argument("--search", choices=SEARCH_MODES, default=DEFAULT_SEARCH)
    evaluate.add_argument("--rerank", action="store_true",
                          help="cross-encode the candidates before answering")
    evaluate.add_argument("--rerank-model", default=RERANK_MODEL,
                          help="HF repo of the ONNX cross-encoder")
    evaluate.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    evaluate.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    evaluate.add_argument("--chat-model", default=CHAT_MODEL,
                          help="Ollama model that answers (e.g. a fine-tuned one)")

    args = parser.parse_args(argv)
    if args.command == "fetch":
        try:
            snap = snapshot.fetch(args.cache, args.ref)
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"ffxiv-datamining {snap.commit[:8]} ({snap.commit_date}), "
              f"game {snap.game_version or 'unknown'}")
    elif args.command == "build":
        from xivlore.build import build as run_build

        manifest = run_build(snapshot.open_snapshot(args.cache), args.out)
        for name, stats in manifest["configs"].items():
            print(f"{name:>13}: {stats['rows']:>9,} rows {stats['characters']:>12,} chars")
        print(f"wrote {args.out}/")
    elif args.command == "push":
        from xivlore.hub import NotPrivateError, push as run_push

        try:
            print(run_push(args.out, args.repo_id))
        except NotPrivateError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    elif args.command == "pull":
        from xivlore.hub import pull as run_pull

        manifest = run_pull(args.out, args.repo_id)
        source = manifest["source"]
        print(f"pulled {args.repo_id} into {args.out}/: ffxiv-datamining "
              f"{source['commit'][:8]}, game {source['game_version'] or 'unknown'}")
    elif args.command == "index":
        from xivlore.rag.index import build_index
        from xivlore.rag.ollama import OllamaError

        def progress(done: int, total: int) -> None:
            print(f"\rembedded {done:,}/{total:,}", end="", file=sys.stderr, flush=True)

        try:
            meta = build_index(args.out, args.index, progress=progress)
        except OllamaError as e:
            print(f"\nerror: {e}", file=sys.stderr)
            return 1
        print(f"\nindexed {meta['chunks']:,} passages into {args.index}/")
    elif args.command == "ask":
        from xivlore.rag import ollama
        from xivlore.rag.answer import ask as run_ask
        from xivlore.rag.index import Index
        from xivlore.rag.ollama import OllamaError

        index = None
        if not args.no_rag:
            try:
                index = Index(args.index)
            except FileNotFoundError as e:
                print(f"error: {e}", file=sys.stderr)
                return 1
            # dist/ is optional here: without it, staleness simply goes unchecked.
            if (args.out / "manifest.json").exists() and index.is_stale(args.out):
                print(f"warning: {args.out}/ or the embedding model changed since indexing;"
                      " run `xivlore index`", file=sys.stderr)
        try:
            rerank = None
            if args.rerank and index is not None:
                from xivlore.rag.rerank import Reranker

                rerank = Reranker(args.rerank_model).scores
            answer = run_ask(args.question, index, k=args.k, search=args.search,
                             chat=partial(ollama.chat, model=args.chat_model),
                             rerank=rerank)
        except OllamaError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        if args.show_context:
            for n, (chunk, score) in enumerate(answer.passages, 1):
                print(f"--- [{n}] {chunk.id} ({score:.3f})\n{chunk.text}\n")
        print(answer.text)
        if answer.passages:
            print("\nSources:")
            for n, (chunk, _) in enumerate(answer.passages, 1):
                print(f"  [{n}] {chunk.title} ({chunk.source_id})")
    elif args.command == "serve":
        import uvicorn

        from xivlore.server import create_app

        try:
            app = create_app(args.index, args.out, chat_model=args.chat_model)
        except FileNotFoundError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        uvicorn.run(app, host=args.host, port=args.port)
    elif args.command == "qa":
        from xivlore.qa import generate
        from xivlore.rag.ollama import OllamaError

        def qa_progress(done: int, total: int) -> None:
            print(f"\rpassages {done:,}/{total:,}", end="", file=sys.stderr, flush=True)

        try:
            stats = generate(args.out, args.pairs, limit=args.limit, seed=args.seed,
                             progress=qa_progress)
        except (FileNotFoundError, OllamaError) as e:
            print(f"\nerror: {e}", file=sys.stderr)
            return 1
        print(f"\n{stats['passages']:,} passages: {stats['pairs']:,} pairs"
              f" ({stats['failures']:,} unparsed, {stats['skipped']:,} already done)")
        print(f"wrote {args.pairs}")
    elif args.command == "refusals":
        from xivlore import refusals as rf
        from xivlore.rag.index import Index
        from xivlore.rag.ollama import OllamaError

        def refusals_progress(done: int, total: int) -> None:
            print(f"\rpassages {done:,}/{total:,}", end="", file=sys.stderr, flush=True)

        try:
            vet = rf.corpus_answerable(Index(args.index))
            stats = rf.generate(args.out, args.refusals, answerable=vet,
                                limit=args.limit, seed=args.seed,
                                progress=refusals_progress)
            count = rf.format_refusals(args.refusals, args.sft / "refusals.jsonl")
        except (FileNotFoundError, OllamaError) as e:
            print(f"\nerror: {e}", file=sys.stderr)
            return 1
        print(f"\n{stats['passages']:,} passages: {stats['pairs']:,} refusal pairs"
              f" ({stats['dropped']:,} likely answerable dropped,"
              f" {stats['failures']:,} unparsed, {stats['skipped']:,} already done)")
        print(f"wrote {args.refusals} and {args.sft}/refusals.jsonl"
              f" ({count:,} training examples)")
    elif args.command == "digest":
        from xivlore import digest as dg
        from xivlore.rag import ollama
        from xivlore.rag.ollama import OllamaError

        def digest_progress(done: int, total: int) -> None:
            print(f"\rtranscripts {done:,}/{total:,}", end="", file=sys.stderr,
                  flush=True)

        try:
            stats = dg.generate(args.out, args.digests, limit=args.limit,
                                seed=args.seed, progress=digest_progress,
                                # Long transcripts need more room than chat's default.
                                chat=partial(ollama.chat, model=args.chat_model,
                                             num_ctx=8192))
            count = dg.write_config(args.digests, args.out)
        except (FileNotFoundError, OllamaError) as e:
            print(f"\nerror: {e}", file=sys.stderr)
            return 1
        print(f"\n{stats['transcripts']:,} transcripts: {stats['kept']:,} digests kept"
              f" ({stats['rejected']:,} rejected for invented names,"
              f" {stats['skipped']:,} already done)")
        print(f"wrote {args.out}/digests ({count:,} rows); run `xivlore index` to serve them")
    elif args.command == "arcs":
        from xivlore import arcs as ar
        from xivlore.rag import ollama
        from xivlore.rag.ollama import OllamaError

        def arc_progress(done: int, total: int) -> None:
            print(f"\rwindows {done:,}/{total:,}", end="", file=sys.stderr, flush=True)

        try:
            stats = ar.generate(args.out, args.digests, args.arcs,
                                window=args.window, progress=arc_progress,
                                # A window of digests outgrows chat's default room.
                                chat=partial(ollama.chat, model=args.chat_model,
                                             num_ctx=8192))
            count = ar.write_config(args.arcs, args.out)
        except (FileNotFoundError, OllamaError) as e:
            print(f"\nerror: {e}", file=sys.stderr)
            return 1
        print(f"\n{stats['windows']:,} windows: {stats['kept']:,} arc digests kept"
              f" ({stats['rejected']:,} rejected for invented names,"
              f" {stats['skipped']:,} already done)")
        print(f"wrote {args.out}/arcs ({count:,} rows); run `xivlore index` to serve them")
    elif args.command == "sft":
        from xivlore.sft import format_pairs

        try:
            counts = format_pairs(args.pairs, args.sft, holdout=args.holdout,
                                  seed=args.seed)
        except (FileNotFoundError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"train {counts['train_pairs']:,} pairs from {counts['train_chunks']:,}"
              f" passages, holdout {counts['holdout_pairs']:,} pairs from"
              f" {counts['holdout_chunks']:,} passages"
              f" ({counts['dropped']:,} vague pairs dropped)")
        print(f"wrote {args.sft}/train.jsonl and {args.sft}/holdout.jsonl")
    elif args.command == "recall":
        from datetime import datetime

        from xivlore import recall as rc
        from xivlore.rag import ollama
        from xivlore.rag.ollama import OllamaError

        def recall_progress(side: str, done: int, total: int) -> None:
            print(f"\r{side} {done:,}/{total:,}", end="", file=sys.stderr, flush=True)

        try:
            results = rc.run(args.sft, sample=args.sample, seed=args.seed,
                             chat=partial(ollama.chat, model=args.chat_model,
                                          temperature=0),
                             progress=recall_progress)
        except (FileNotFoundError, OllamaError) as e:
            print(f"\nerror: {e}", file=sys.stderr)
            return 1
        print("\n" + rc.summary(results))
        # Reports quote game text, so they stay under .cache/ with the index.
        args.reports.mkdir(parents=True, exist_ok=True)
        model_slug = args.chat_model.replace("/", "-").replace(":", "-")
        path = args.reports / f"{datetime.now():%Y%m%d-%H%M%S}-recall-{model_slug}.md"
        path.write_text(rc.report(results))
        print(f"wrote {path}")
    elif args.command == "eval":
        from datetime import datetime

        from xivlore.rag import evaluate as ev
        from xivlore.rag.index import Index
        from xivlore.rag.ollama import OllamaError

        try:
            rerank = None
            if args.rerank:
                from xivlore.rag.rerank import Reranker

                rerank = Reranker(args.rerank_model).scores
            index = Index(args.index)
            results = ev.run(ev.load_questions(args.questions), index, k=args.k,
                             search=args.search, rerank=rerank,
                             chat=partial(ev.greedy_chat, model=args.chat_model))
        except (FileNotFoundError, OllamaError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        for r in results:
            print(f"{r.question.id:<30} no retrieval {'pass' if r.plain_pass else 'FAIL'}"
                  f"  with retrieval {'pass' if r.grounded_pass else 'FAIL'}")
        print(ev.summary(results))
        # Reports quote game text, so they stay under .cache/ with the index.
        args.reports.mkdir(parents=True, exist_ok=True)
        model_slug = args.chat_model.replace("/", "-").replace(":", "-")
        search_slug = f"{args.search}-rerank" if args.rerank else args.search
        path = args.reports / f"{datetime.now():%Y%m%d-%H%M%S}-{search_slug}-{model_slug}.md"
        path.write_text(ev.report(results))
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
