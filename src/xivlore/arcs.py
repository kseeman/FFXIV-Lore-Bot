"""Write arc digests: one synthesized summary per stretch of a questline.

Per-transcript digests (``xivlore digest``) gave every scene its summary, but
they speak each scene's language: the digest that names all five Warriors of
Darkness never says "Warriors of Darkness", because that one scene never does.
Questions use the story's meta-vocabulary; single scenes rarely contain it.

An arc digest is written one level up: the kept digests of a questline — the
game's own ``journal_genre``, in quest order — are handed back to the model a
window at a time, and it writes what the storyline as a whole established.
Group names and member names finally co-occur in one passage, in the words a
question would use.

Faithfulness is transitive: an arc digest is gated against the digests it was
written from, and each of those was gated against its raw transcript, so no
name reaches the corpus that the game text never states.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from xivlore.digest import DIGEST_SCHEMA, _digest_one, unsupported_names
from xivlore.qa import Chat, _done_ids
from xivlore.rag import ollama

SYSTEM = """\
You distill one stretch of a Final Fantasy XIV questline into a lore digest \
for a reference library. You are given the questline's name and summaries of \
its quests in story order. Write six to twelve plain sentences stating what \
the storyline as a whole established: who did what and what became of them, \
and — above all — the facts no single quest states whole. When a group, \
family, order, or set of foes emerges across the quests, name the group and \
list every named member together in one sentence. Write standalone prose — \
never "this questline" or "these quests" — and use only facts and names from \
the summaries. Reply with the digest text alone."""

# Quests per arc digest: wide enough that a group's name and its members,
# revealed scenes apart, land in the same window.
WINDOW = 16
# A trailing window this small joins the one before it instead.
MIN_WINDOW = 3


def arc_windows(dist_dir: Path, digests_path: Path, window: int = WINDOW) -> list[dict]:
    """The questline windows to digest, built from kept per-quest digests.

    Quests with a ``journal_genre`` are grouped by it, ordered by level then
    quest id (release order, which is story order within a questline), and
    split into runs of ``window``. Quests whose digest was rejected are
    skipped; other categories (npc, cutscene, duty) have no questline and
    stay per-transcript only.
    """
    digests = {}
    if digests_path.exists():
        for line in digests_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("digest"):
                digests[record["chunk_id"]] = record["digest"]

    genres: dict[str, list[dict]] = {}
    for row in pq.read_table(dist_dir / "transcripts").to_pylist():
        if row["category"] != "quest" or not row["journal_genre"]:
            continue
        if row["id"] not in digests:
            continue
        genres.setdefault(row["journal_genre"], []).append(row)

    windows = []
    for genre, rows in sorted(genres.items()):
        rows.sort(key=lambda r: (int(r["level"] or 0), int(r["quest_id"] or 0)))
        runs = [rows[i:i + window] for i in range(0, len(rows), window)]
        if len(runs) > 1 and len(runs[-1]) < min(MIN_WINDOW, window):
            runs[-2:] = [runs[-2] + runs[-1]]
        for n, run in enumerate(runs, 1):
            windows.append({
                "id": f"arc/{_slug(genre)}/{n:03d}",
                "genre": genre,
                "expansion": run[0]["expansion"],
                "titles": [r["title"] for r in run],
                "source_ids": [r["id"] for r in run],
                "text": f"Questline: {genre}\n\n" + "\n".join(
                    f"{r['title']}: {digests[r['id']]}" for r in run),
            })
    return windows


def generate(
    dist_dir: Path,
    digests_path: Path,
    arcs_path: Path,
    chat: Chat = ollama.chat,
    window: int = WINDOW,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Digest every questline window into ``arcs_path``; return counts."""
    windows = arc_windows(dist_dir, digests_path, window)
    done = _done_ids(arcs_path)
    todo = [w for w in windows if w["id"] not in done]

    kept = rejected = 0
    arcs_path.parent.mkdir(parents=True, exist_ok=True)
    with arcs_path.open("a", encoding="utf-8") as out:
        for n, win in enumerate(todo, 1):
            digest = _digest_one(win["text"], chat, system=SYSTEM)
            invented = unsupported_names(digest, win["text"])
            if invented:
                # Arc digests synthesize harder than per-scene ones and trip
                # the gate more (misspellings, coined compounds, names from
                # world knowledge). One retry naming the offenders recovers
                # most; what still fails is rejected as usual.
                told = SYSTEM + ("\nThese words are banned; do not write them: "
                                 + ", ".join(sorted(invented)) + ".")
                digest = _digest_one(win["text"], chat, system=told)
                invented = unsupported_names(digest, win["text"])
            record = {"chunk_id": win["id"], "genre": win["genre"],
                      "expansion": win["expansion"],
                      "source_id": win["source_ids"][0],
                      "title": _title(win)}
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
    return {"windows": len(windows), "kept": kept, "rejected": rejected,
            "skipped": len(windows) - len(todo)}


def write_config(arcs_path: Path, dist_dir: Path) -> int:
    """Write kept arc digests as the corpus's ``arcs`` config; return the count.

    Also updates ``manifest.json``: the new config's stats, and ``built_at``,
    so a served index reports itself stale until ``xivlore index`` reruns.
    """
    if not arcs_path.exists():
        raise FileNotFoundError(f"no {arcs_path}; run `xivlore arcs` first")
    rows = []
    for line in arcs_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("digest"):
            rows.append({
                "id": record["chunk_id"],
                "source_id": record["source_id"],
                "category": "arc",
                "title": record["title"],
                "expansion": record["expansion"],
                "text": record["digest"],
            })

    config_dir = dist_dir / "arcs"
    config_dir.mkdir(parents=True, exist_ok=True)
    for stale in config_dir.glob("*.parquet"):
        stale.unlink()
    pq.write_table(pa.Table.from_pylist(rows, schema=DIGEST_SCHEMA),
                   config_dir / "train-00000-of-00001.parquet",
                   compression="zstd")

    from datetime import UTC, datetime

    manifest_path = dist_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.setdefault("configs", {})["arcs"] = {
        "rows": len(rows),
        "characters": sum(len(r["text"]) for r in rows),
    }
    manifest["built_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return len(rows)


def _slug(genre: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", genre.lower()).strip("-")


def _title(win: dict) -> str:
    titles = win["titles"]
    span = titles[0] if len(titles) == 1 else f"{titles[0]} to {titles[-1]}"
    return f"{win['genre']}: {span} (arc digest)"
