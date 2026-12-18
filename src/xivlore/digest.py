"""Write lore digests: one synthesized summary per transcript, into the corpus.

Raw game text tells the story the way the game does — scattered across scenes,
never stating plainly what a whole questline established. Retrieval inherits
that: an enumeration question ("name the five...") has no single passage to
find. A digest is that missing passage, written by the local model from one
full transcript: a few sentences of standalone prose naming the people, places,
and outcomes. Digests join the corpus as their own config and are indexed
beside the raw text, so synthesis questions can retrieve synthesis documents
while every claim stays traceable to its source transcript.

Model-written text entering the trusted corpus is a new hallucination surface,
so each digest passes a faithfulness gate before it is kept: every proper noun
in the digest must appear in the source transcript. A digest that invents a
name is recorded as rejected, with the names that sank it, and never reaches
the corpus.

Like ``xivlore qa``, generation resumes: transcripts already recorded are
skipped. Digests distill game text, so the raw generation file stays under
``.cache/``; the kept digests are written into ``dist/`` by ``write_config``,
where ``push`` and ``pull`` carry them with the rest of the corpus.
"""

import json
import random
import re
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from xivlore.qa import Chat, _done_ids
from xivlore.rag import ollama
from xivlore.recall import STOPWORDS

SYSTEM = """\
You distill one Final Fantasy XIV quest transcript into a lore digest for a \
reference library. Write three to eight plain sentences stating what happened: \
name the people, places, and things involved and what became of them, \
including lists the scenes only imply (members of a group, names revealed one \
at a time). Write standalone prose — never "this quest" or "the transcript" — \
and use only facts and names from the transcript. Reply with the digest text \
alone."""

# The transcript text handed to the model; p99 of transcripts fits whole. A
# character cap only approximates tokens, so a dense transcript can still
# overflow the model's context: generate() retries those with a halved cap.
INPUT_CAP = 28_000

DIGEST_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("source_id", pa.string()),
    ("category", pa.string()),
    ("title", pa.string()),
    ("expansion", pa.string()),
    ("text", pa.string()),
])


def generate(
    dist_dir: Path,
    digests_path: Path,
    chat: Chat = ollama.chat,
    limit: int = 0,
    seed: int = 0,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Digest ``limit`` transcripts (0: all) into ``digests_path``; return counts."""
    rows = pq.read_table(dist_dir / "transcripts").to_pylist()
    random.Random(seed).shuffle(rows)
    if limit:
        rows = rows[:limit]
    done = _done_ids(digests_path)
    todo = [r for r in rows if r["id"] not in done]

    kept = rejected = 0
    digests_path.parent.mkdir(parents=True, exist_ok=True)
    with digests_path.open("a", encoding="utf-8") as out:
        for n, row in enumerate(todo, 1):
            digest = _digest_one(row["text"], chat)
            invented = unsupported_names(digest, row["text"])
            record = {"chunk_id": row["id"], "title": row["title"],
                      "expansion": row["expansion"]}
            if invented:
                rejected += 1
                record |= {"digest": None, "invented": sorted(invented)}
            else:
                kept += 1
                record |= {"digest": digest}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            if progress:
                progress(n, len(todo))
    return {"transcripts": len(todo), "kept": kept, "rejected": rejected,
            "skipped": len(rows) - len(todo)}


def _digest_one(text: str, chat: Chat, system: str = SYSTEM) -> str:
    """Digest one transcript, halving the input on context overflow.

    ``INPUT_CAP`` counts characters, not tokens, so a dense transcript can
    still overflow the model's context and fail the request. A shorter input
    cures that, so each failure retries at half the cap; anything else — the
    server down, the model missing — fails every cap the same way, and the
    last attempt's error propagates and stops the run.
    """
    for cap in (INPUT_CAP, INPUT_CAP // 2, INPUT_CAP // 4):
        try:
            return chat([
                {"role": "system", "content": system},
                {"role": "user", "content": text[:cap]},
            ]).strip()
        except ollama.OllamaError:
            if cap == INPUT_CAP // 4:
                raise
    raise AssertionError("unreachable")


def unsupported_names(digest: str, source: str) -> set[str]:
    """Proper nouns in ``digest`` that ``source`` never mentions.

    The gate for invented names only: paraphrase is the digest's whole point,
    so lowercase words are not checked, and a capitalized word opening a
    sentence is taken as prose ("Someone", "Later"), not a name — a real name
    recurs mid-sentence. Possessives and plurals of a name the source does
    state are accepted.
    """
    haystack = source.lower()
    names = set()
    for match in re.finditer(r"[A-Z][\w'-]{2,}", digest):
        before = digest[:match.start()].rstrip(" \"'")
        if before and before[-1] not in ".!?\n:;—" and match.group().lower() not in STOPWORDS:
            names.add(match.group())
    invented = set()
    for name in names:
        forms = {name.lower()}
        forms.add(name.lower().removesuffix("'s"))
        forms.add(name.lower().removesuffix("s"))
        if not any(form in haystack for form in forms):
            invented.add(name)
    return invented


def write_config(digests_path: Path, dist_dir: Path) -> int:
    """Write kept digests as the corpus's ``digests`` config; return the count.

    Also updates ``manifest.json``: the new config's stats, and ``built_at``,
    so a served index reports itself stale until ``xivlore index`` reruns.
    """
    if not digests_path.exists():
        raise FileNotFoundError(f"no {digests_path}; run `xivlore digest` first")
    rows = []
    for line in digests_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("digest"):
            rows.append({
                "id": f"digest/{record['chunk_id']}",
                "source_id": record["chunk_id"],
                "category": "digest",
                "title": f"{record['title']} (digest)",
                "expansion": record["expansion"],
                "text": record["digest"],
            })

    config_dir = dist_dir / "digests"
    config_dir.mkdir(parents=True, exist_ok=True)
    for stale in config_dir.glob("*.parquet"):
        stale.unlink()
    pq.write_table(pa.Table.from_pylist(rows, schema=DIGEST_SCHEMA),
                   config_dir / "train-00000-of-00001.parquet",
                   compression="zstd")

    from datetime import UTC, datetime

    manifest_path = dist_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.setdefault("configs", {})["digests"] = {
        "rows": len(rows),
        "characters": sum(len(r["text"]) for r in rows),
    }
    manifest["built_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return len(rows)
