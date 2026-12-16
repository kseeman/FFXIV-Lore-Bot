"""Measure what fine-tuning taught: recall on trained-on versus held-out pairs.

The ``xivlore sft`` split is by passage, so the two files differ in exactly one
respect: whether the model saw the passage's pairs during training. Asking the
tuned model each question bare — same plain system prompt as training, no
retrieval, temperature 0 — and grading both sides identically therefore
isolates memorization: a gap between the sides is knowledge that training
pushed into the weights, and the held-out side alone shows what transferred to
material the model never saw.

Grading is deliberately symmetric and crude: a reply passes when it mentions
at least half of the reference answer's content words. The absolute pass rates
lean on that choice; the *gap* between the sides, graded the same way, is the
measurement.
"""

import json
import random
import re
from pathlib import Path

from xivlore.rag import ollama
from xivlore.rag.answer import PLAIN_SYSTEM

# Words too common to count as evidence the model knows the specific answer.
STOPWORDS = frozenset("""
    a an the and or but of to in on at for with from by as is are was were be
    been being it its this that these those they them their there then than
    which who whom whose what when where how not no nor all any both each more
    most other some such only own same so very can will just also into over
    under after before between during through about against
    """.split())


def keywords(text: str) -> set[str]:
    """The content words a reply must echo: 4+ letters, not a stopword."""
    return {w for w in re.findall(r"[a-z']+", text.lower())
            if len(w) >= 4 and w not in STOPWORDS}


def passes(reply: str, answer: str) -> bool:
    expected = keywords(answer)
    if not expected:
        return False
    found = expected & keywords(reply)
    return len(found) * 2 >= len(expected)


def run(
    sft_dir: Path,
    chat=ollama.chat,
    sample: int = 200,
    seed: int = 0,
    progress=None,
) -> dict:
    """Quiz the model bare on a seeded sample from each side; return results.

    The result maps each side ("trained", "held-out") to a list of
    ``(question, answer, reply, passed)`` tuples.
    """
    sides = {"trained": "train.jsonl", "held-out": "holdout.jsonl"}
    results: dict[str, list] = {}
    for side, name in sides.items():
        path = sft_dir / name
        if not path.exists():
            raise FileNotFoundError(f"no {path}; run `xivlore sft` first")
        examples = [json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()]
        random.Random(seed).shuffle(examples)
        examples = examples[:sample]
        rows = []
        for n, example in enumerate(examples, 1):
            question = example["messages"][1]["content"]
            answer = example["messages"][2]["content"]
            reply = chat([
                {"role": "system", "content": PLAIN_SYSTEM},
                {"role": "user", "content": question},
            ])
            rows.append((question, answer, reply, passes(reply, answer)))
            if progress:
                progress(side, n, len(examples))
        results[side] = rows
    return results


def summary(results: dict) -> str:
    lines = []
    for side, rows in results.items():
        passed = sum(1 for *_, ok in rows if ok)
        lines.append(f"{side}: {passed}/{len(rows)}"
                     f" ({passed / len(rows):.0%})" if rows else f"{side}: 0/0")
    return "\n".join(lines)


def report(results: dict) -> str:
    """A full transcript for reading through, matching the eval's habit."""
    parts = [f"# Trained-on versus held-out recall\n\n```\n{summary(results)}\n```\n"]
    for side, rows in results.items():
        parts.append(f"\n## {side}\n")
        for question, answer, reply, ok in rows:
            parts.append(f"\n### {'PASS' if ok else 'FAIL'}: {question}\n\n"
                         f"- expected: {answer}\n- got: {reply}\n")
    return "".join(parts)
