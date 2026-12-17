"""Write refusal training pairs: questions the game text cannot answer.

Every pair from ``xivlore qa`` is a confident answer, and training on those
alone taught the model to always answer — the eval's "not in the game"
refusals collapsed from 4/4 to 0/4. The antidote is examples of declining:
questions in the same register as real ones, about the corpus's own people
and places, asking for trivia the game never states (a favourite food, a
birthday, a pet's name), each answered with a refusal.

The generator model writes the questions from one passage at a time, so they
name real entities and read like genuine lore questions. Two guards keep the
labels honest: a keyword search against the index drops any question the
corpus can probably answer, and the refusal answers rotate through a fixed
pool of phrasings so the model learns the habit, not one sentence.

Like ``xivlore qa``, runs resume: passages already recorded are skipped. The
questions name game entities, so the output belongs under ``.cache/``.
"""

import json
import random
from collections.abc import Callable
from pathlib import Path

from xivlore.qa import Chat, _done_ids
from xivlore.rag import ollama
from xivlore.rag.chunks import chunk_corpus
from xivlore.recall import keywords
from xivlore.sft import _example

SYSTEM = """\
You write trick questions for training a Final Fantasy XIV lore assistant to \
admit what the game text does not say. From the passage of game text you are \
given, pick one to three of the named people, places, or things, and for each \
write a question asking for trivia that game text never states: a favourite \
food or colour, a birthday, an exact age or height, the name of a pet or \
childhood friend, a daily routine, or the like. Each question must stand \
alone: name who or what it asks about, and never refer to "this passage" or \
"the text". Reply with only a JSON array of question strings like ["..."]."""

# The habit being taught, in the grounded prompt's own words and the natural
# variants of it; rotating through them trains the refusal, not a sentence.
REFUSALS = (
    "I could not find that in the game text.",
    "The game text doesn't say.",
    "The game text does not mention that.",
    "I couldn't find anything about that in the game text.",
    "That is not specified in the game text.",
    "The game text does not contain that information.",
)

# A question whose content words almost all appear together in one passage is
# too likely answerable to make a trustworthy refusal example.
ANSWERABLE_OVERLAP = 0.8


def generate(
    dist_dir: Path,
    out_path: Path,
    chat: Chat = ollama.chat,
    answerable: Callable[[str], bool] | None = None,
    limit: int = 1000,
    seed: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Write refusal pairs for ``limit`` passages to ``out_path``; return counts.

    ``seed`` shuffles which passages are sampled; the default differs from
    ``qa``'s so the questions spread beyond the answer-pair passages.
    ``answerable`` vets each question; questions it flags are dropped.
    """
    chunks = chunk_corpus(dist_dir)
    random.Random(seed).shuffle(chunks)
    if limit:
        chunks = chunks[:limit]
    done = _done_ids(out_path)
    todo = [c for c in chunks if c.id not in done]

    pairs = dropped = failures = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as out:
        for n, chunk in enumerate(todo, 1):
            reply = chat([
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": chunk.text},
            ])
            questions = parse_questions(reply)
            if questions is None:
                failures += 1
                questions = []
            kept = []
            for question in questions:
                if answerable is not None and answerable(question):
                    dropped += 1
                    continue
                kept.append({"question": question,
                             "answer": REFUSALS[pairs % len(REFUSALS)]})
                pairs += 1
            record = {"chunk_id": chunk.id, "source_id": chunk.source_id,
                      "title": chunk.title, "category": chunk.category,
                      "pairs": kept}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            if progress:
                progress(n, len(todo))
    return {"passages": len(todo), "pairs": pairs, "dropped": dropped,
            "failures": failures, "skipped": len(chunks) - len(todo)}


def parse_questions(reply: str) -> list[str] | None:
    """The questions in the model's reply, or None when no JSON array parses."""
    start, end = reply.find("["), reply.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        items = json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(items, list):
        return None
    return [item.strip() for item in items
            if isinstance(item, str) and item.strip()]


def corpus_answerable(index) -> Callable[[str], bool]:
    """A vet that asks the keyword index whether one passage covers a question."""
    def stems(text: str) -> set[str]:
        # "loves" should cover "love": singular/plural is not a different fact.
        return {w.removesuffix("s") for w in keywords(text)}

    def answerable(question: str) -> bool:
        wanted = stems(question)
        if not wanted:
            return True  # nothing distinctive to refuse about
        top = index.search(question, 1, mode="keyword")
        if not top:
            return False
        found = wanted & stems(top[0][0].text)
        return len(found) >= ANSWERABLE_OVERLAP * len(wanted)
    return answerable


def format_refusals(refusals_path: Path, sft_path: Path) -> int:
    """Rewrite generated refusal pairs as chat-format examples; return the count.

    All of them train: refusals are a habit, not facts, so none are held out
    and ``train.jsonl`` stays untouched for the recall comparison.
    """
    if not refusals_path.exists():
        raise FileNotFoundError(f"no {refusals_path}; run `xivlore refusals` first")
    records = [json.loads(line)
               for line in refusals_path.read_text(encoding="utf-8").splitlines()]
    count = 0
    sft_path.parent.mkdir(parents=True, exist_ok=True)
    with sft_path.open("w", encoding="utf-8") as out:
        for record in records:
            for pair in record["pairs"]:
                out.write(json.dumps(_example(record["chunk_id"], pair),
                                     ensure_ascii=False) + "\n")
                count += 1
    return count
