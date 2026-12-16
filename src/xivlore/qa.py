"""Write question/answer training pairs from the corpus with the local model.

Each retrieval passage (the same chunking ``xivlore index`` embeds) is shown to
the chat model, which writes one to three pairs grounded in it. One JSONL
record per passage keeps the pairs together with the passage's ids, so a
training example can be traced to its source — and eval questions can later be
split into "source was in the training data" versus held out.

A full corpus takes many hours, so runs resume: passages already recorded in
the output file are skipped, and a partial trailing line from an interrupted
write is dropped and redone. A passage whose reply did not parse is recorded
with no pairs and is not retried; delete its line to retry it. Which passages
``--limit`` picks is deterministic for a given build and seed, so a resumed run
continues the same selection.

The pairs quote game text, so the file belongs under ``.cache/``, outside both
git and the ``dist/`` folder that ``push`` uploads.
"""

import json
import random
from collections.abc import Callable
from pathlib import Path

from xivlore.rag import ollama
from xivlore.rag.chunks import chunk_corpus

SYSTEM = """\
You write question/answer pairs for training a Final Fantasy XIV lore assistant, \
from one passage of game text at a time. Write one to three pairs. Each question \
must stand alone: name the people, places, and things it asks about, and never \
refer to "this passage", "the quest", "the text", "the speaker", or "the \
narrator". When the passage names nobody, ask about the named things instead. \
Each answer must be fully \
supported by the passage, in one to three sentences of your own words. Reply \
with only a JSON array like [{"q": "...", "a": "..."}]."""

Chat = Callable[[list[dict]], str]


def generate(
    dist_dir: Path,
    pairs_path: Path,
    chat: Chat = ollama.chat,
    limit: int = 0,
    seed: int = 0,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Write pairs for the build in ``dist_dir`` to ``pairs_path``; return counts.

    ``limit`` stops after that many passages (0 means all), chosen in an order
    shuffled by ``seed`` so a sample spans the whole corpus rather than its
    first quests.
    """
    chunks = chunk_corpus(dist_dir)
    random.Random(seed).shuffle(chunks)
    if limit:
        chunks = chunks[:limit]
    done = _done_ids(pairs_path)
    todo = [c for c in chunks if c.id not in done]

    pairs = failures = 0
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    with pairs_path.open("a", encoding="utf-8") as out:
        for n, chunk in enumerate(todo, 1):
            reply = chat([
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": chunk.text},
            ])
            parsed = parse_pairs(reply)
            if parsed is None:
                failures += 1
                parsed = []
            pairs += len(parsed)
            record = {"chunk_id": chunk.id, "source_id": chunk.source_id,
                      "title": chunk.title, "category": chunk.category,
                      "pairs": parsed}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            if progress:
                progress(n, len(todo))
    return {"passages": len(todo), "pairs": pairs, "failures": failures,
            "skipped": len(chunks) - len(todo)}


def parse_pairs(reply: str) -> list[dict] | None:
    """The pairs in the model's reply, or None when no JSON array parses.

    Tolerates code fences and prose around the array. Items that are not an
    object with a non-empty ``q`` and ``a`` are dropped.
    """
    start, end = reply.find("["), reply.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        items = json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(items, list):
        return None
    pairs = []
    for item in items:
        if not isinstance(item, dict):
            continue
        q, a = item.get("q"), item.get("a")
        if isinstance(q, str) and q.strip() and isinstance(a, str) and a.strip():
            pairs.append({"question": q.strip(), "answer": a.strip()})
    return pairs


def _done_ids(path: Path) -> set[str]:
    """Chunk ids already recorded; malformed lines are dropped from the file."""
    if not path.exists():
        return set()
    lines = path.read_text(encoding="utf-8").splitlines()
    ids, valid = set(), []
    for line in lines:
        try:
            ids.add(json.loads(line)["chunk_id"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        valid.append(line)
    if len(valid) != len(lines):
        path.write_text("".join(line + "\n" for line in valid), encoding="utf-8")
    return ids
