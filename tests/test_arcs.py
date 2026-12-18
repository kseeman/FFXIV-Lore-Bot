import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from xivlore.arcs import arc_windows, generate, write_config
from xivlore.build import TRANSCRIPT_SCHEMA
from xivlore.rag.chunks import chunk_corpus


@pytest.fixture
def arc_dist(dist_dir, tmp_path):
    """The shared corpus, its transcripts replaced by one five-quest questline
    (plus one genre-less npc transcript), with kept digests for all but one."""
    quests = [
        dict.fromkeys(TRANSCRIPT_SCHEMA.names) | {
            "id": f"quest/Q{n}", "category": "quest", "title": f"Quest {n}",
            "quest_id": 100 + n, "level": 50 + n,
            "journal_genre": "Seventh Umbral Era", "expansion": "A Realm Reborn",
            "text": f"Quest {n}\n\nA: hi",
        }
        for n in range(5)
    ]
    npc = dict.fromkeys(TRANSCRIPT_SCHEMA.names) | {
        "id": "npc/N", "category": "npc", "title": "N", "text": "N\n\nA: hi",
    }
    pq.write_table(pa.Table.from_pylist([*quests, npc], schema=TRANSCRIPT_SCHEMA),
                   dist_dir / "transcripts" / "train-00000-of-00001.parquet")

    digests = tmp_path / "digests.jsonl"
    with digests.open("w") as out:
        for n in range(5):
            record = {"chunk_id": f"quest/Q{n}", "title": f"Quest {n}",
                      "expansion": "A Realm Reborn",
                      "digest": f"Ardbert did deed {n}." if n != 3 else None}
            out.write(json.dumps(record) + "\n")
        out.write(json.dumps({"chunk_id": "npc/N", "title": "N",
                              "expansion": None, "digest": "N spoke."}) + "\n")
    return dist_dir, digests


def test_arc_windows_order_grouping_and_remainder_fold(arc_dist):
    dist, digests = arc_dist
    # 4 kept quest digests (Q3 rejected, npc skipped); window=3 would leave a
    # 1-quest remainder, which folds into the previous window.
    (window,) = arc_windows(dist, digests, window=3)
    assert window["id"] == "arc/seventh-umbral-era/001"
    assert window["titles"] == ["Quest 0", "Quest 1", "Quest 2", "Quest 4"]
    assert window["source_ids"][0] == "quest/Q0"
    assert "Questline: Seventh Umbral Era" in window["text"]
    assert "Quest 4: Ardbert did deed 4." in window["text"]

    two = arc_windows(dist, digests, window=2)
    assert [w["id"] for w in two] == ["arc/seventh-umbral-era/001",
                                     "arc/seventh-umbral-era/002"]


def test_generate_gates_and_resumes(arc_dist, tmp_path):
    dist, digests = arc_dist
    arcs = tmp_path / "arcs.jsonl"
    stats = generate(dist, digests, arcs, chat=lambda m: "The hero Ardbert did every deed.")
    assert stats == {"windows": 1, "kept": 1, "rejected": 0, "skipped": 0}
    record = json.loads(arcs.read_text())
    assert record["title"] == "Seventh Umbral Era: Quest 0 to Quest 4 (arc digest)"

    stats = generate(dist, digests, arcs, chat=lambda m: pytest.fail("should not re-ask"))
    assert stats == {"windows": 1, "kept": 0, "rejected": 0, "skipped": 1}

    rejecting = tmp_path / "arcs2.jsonl"
    stats = generate(dist, digests, rejecting, chat=lambda m: "He met Zenos there.")
    record = json.loads(rejecting.read_text())
    assert stats["rejected"] == 1 and record["digest"] is None
    assert record["invented"] == ["Zenos"]


def test_generate_retries_once_naming_the_invented_words(arc_dist, tmp_path):
    dist, digests = arc_dist
    systems = []

    def slips_then_recovers(messages):
        systems.append(messages[0]["content"])
        return "He met Zenos there." if len(systems) == 1 else "The hero Ardbert won."

    arcs = tmp_path / "arcs.jsonl"
    stats = generate(dist, digests, arcs, chat=slips_then_recovers)
    assert stats["kept"] == 1 and stats["rejected"] == 0
    assert "banned" in systems[1] and "Zenos" in systems[1]


def test_write_config_adds_arcs_to_corpus_and_manifest(arc_dist, tmp_path):
    dist, digests = arc_dist
    arcs = tmp_path / "arcs.jsonl"
    generate(dist, digests, arcs, chat=lambda m: "Ardbert did every deed.")

    assert write_config(arcs, dist) == 1
    manifest = json.loads((dist / "manifest.json").read_text())
    assert manifest["configs"]["arcs"]["rows"] == 1
    (chunk,) = [c for c in chunk_corpus(dist) if c.category == "arc"]
    assert chunk.id == "arc/seventh-umbral-era/001"
    assert chunk.source_id == "quest/Q0"
    assert chunk.title.endswith("(arc digest)") and "Ardbert" in chunk.text

    with pytest.raises(FileNotFoundError, match="xivlore arcs"):
        write_config(tmp_path / "missing.jsonl", dist)
