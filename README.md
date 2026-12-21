# ffxivLoreBot

A Final Fantasy XIV lore chat model, starting with its training corpus.

The system at a glance — what the pieces are and how data flows between them —
is mapped in [docs/architecture.md](docs/architecture.md). The decisions that
shaped it — what was chosen, what was considered, and what it cost — are
recorded in [docs/adr/](docs/adr/README.md).

## Corpus builder (`xivlore`)

`xivlore` compiles English in-game text into a Hugging Face dataset:

| Config | One row is |
|---|---|
| `transcripts` (default) | a quest, voiced cutscene, or NPC conversation as `Speaker: line` text |
| `dialogue` | one line, with speaker, line kind, and quest metadata |
| `descriptions` | flavour text for an item, minion, mount, card, fish, place, FATE, or leve |

The source is [xivapi/ffxiv-datamining](https://github.com/xivapi/ffxiv-datamining),
a CSV mirror of the game's text sheets. Only the English CSVs are downloaded,
about 220 MB.

```sh
uv sync
uv run xivlore fetch                 # sparse-clone or update into .cache/
uv run xivlore build                 # write Parquet configs and dataset card to dist/
uv run hf auth login                 # once, with a write token
uv run xivlore push <user>/ffxiv-lore
```

`fetch --ref <commit>` pins an upstream commit. Every build records the
upstream commit and game patch in `dist/manifest.json` and in the dataset card.

On a machine that should not (or cannot) rebuild — a deployment host, for
example — `xivlore pull <user>/ffxiv-lore` downloads a pushed build into
`dist/` instead; `xivlore index` works on the result either way, so Hugging
Face is the only channel a build ever travels through.

Then, from any project:

```python
from datasets import load_dataset

transcripts = load_dataset("<user>/ffxiv-lore", split="train")
lines = load_dataset("<user>/ffxiv-lore", "dialogue", split="train")
```

A private dataset needs `hf auth login` (or `HF_TOKEN`) on the machine that loads it.

### Copyright

The game text is © SQUARE ENIX and is not licensed for redistribution. `push`
creates the dataset private and refuses to upload to a public repository.
Neither the raw CSVs (`.cache/`) nor the built dataset (`dist/`) are committed
here.

### Adding a source

Each source lives in `src/xivlore/sources/<name>/` and yields records for the
build step (`src/xivlore/build.py`) to write as Parquet configs.

## Lore digests (`xivlore digest`)

Game text tells its story the way the game does — scattered across scenes. No
single passage says "the five Warriors of Darkness were...", so no retrieval
can find one, and enumeration questions fail. `xivlore digest` writes that
missing passage for every transcript: the local model distills each quest into
a few sentences of standalone prose naming the people, places, and outcomes,
and the digests join the corpus as their own config (`dist/digests`), indexed
beside the raw text and carried by `push`/`pull` like everything else.

```sh
uv run xivlore digest        # all 6,316 transcripts, resumable; then:
uv run xivlore index
```

Model-written text entering the trusted corpus is a new hallucination surface,
so every digest passes a faithfulness gate: any proper noun the source
transcript never mentions rejects the digest (the names are recorded with it).
Each digest's `source_id` traces it to the transcript it distills.

## Arc digests (`xivlore arcs`)

Per-transcript digests speak each scene's language: the digest naming all five
Warriors of Darkness never says "Warriors of Darkness", because that one scene
never does — questions use the story's meta-vocabulary, and the eval showed
retrieval walking straight past the right digests. `xivlore arcs` writes one
level up: the kept digests of a questline (the game's own `journal_genre`, in
quest order) are handed back to the model sixteen quests at a time, and it
states what the storyline as a whole established — groups named beside their
members, outcomes in the words a question would use.

```sh
uv run xivlore arcs          # ~400 windows over the kept digests; then:
uv run xivlore index
```

Faithfulness is transitive: an arc digest is gated against the digests it was
written from, each of which was gated against its raw transcript, so no name
reaches the corpus that the game text never states. Arc digests join the
corpus as `dist/arcs` (category `arc`).

## Asking questions (`xivlore ask`)

A retrieval prototype answers lore questions with a local model through
[Ollama](https://ollama.com): it finds the passages of game text closest to the
question and has the model answer from them, citing each one.

```sh
ollama pull embeddinggemma           # embeds passages and questions
ollama pull gemma4:12b-it-qat        # writes the answers
uv run xivlore index                 # embed a build into .cache/index/ (about 12 minutes)
uv run xivlore ask "Who leads the Crystarium?"
uv run xivlore ask --no-rag "Who leads the Crystarium?"   # the model alone
```

`--show-context` prints the retrieved passages. `--search` picks how they are
found: `vector` (by meaning), `keyword` (exact words, via SQLite full-text
search), or `hybrid` (both rankings merged, the default). The default model fits a
12 GB GPU; the embedder is unloaded after each question to leave it room.

`xivlore eval` runs every question in `eval/questions.jsonl` with and without
retrieval and writes the answers side by side to `.cache/eval/`. Each question
has an expected answer, keywords a correct answer must mention (any of several
alternatives can count), and optionally words that mark a wrong answer. Each is
also tagged with a category (main story, side content, descriptions, not in the
game, multi-scene) and the expansion whose content answers it; the summary
breaks pass rates down by both, so a score change can be traced to a stratum. The
model answers at temperature 0, so repeated runs score the same. The index
and reports quote game text, so both stay under `.cache/`. The questions file
is committed, so it holds only questions and short answers, not quoted text.

### Reranking (on by default)

First-stage search scores question and passage separately, so it can sweep all
77K passages but never reads them together. Reranking adds a second stage: the
first stage nominates 50 candidates, a cross-encoder (278M parameters, ONNX,
on the CPU so the GPU stays with the chat model) reads each candidate *with*
the question, and the best `k` by its scores go into the prompt. It costs
about half a second and is on by default for `ask` and `POST /ask`
(`--no-rerank` / `"rerank": false` turn it off); the eval keeps it an explicit
`--rerank` so configurations stay comparable. `--rerank-model` swaps the model.

Both the model and the default were chosen by measurement ([ADR
0010](docs/adr/0010-rerank-by-default.md)): jina-reranker-v2 beat no-reranker
at every corpus stage (84 vs 82 before digests, 86 vs 79 after, 86 vs 81 with
arcs, of 117), while the textbook MS MARCO MiniLM scored *worse* than nothing
(69 vs 75 of 97) — a reranker is only as good as its fit to the corpus, so
measure before trusting one. When 6,000+ synthesized passages joined the
index, plain hybrid got noisier while the reranker filtered them into the
project's best scores. Models download once from Hugging Face on first use.
The same pipeline with the stock 12B reader scores 94/117 — a slower
"quality mode" one flag away: `--chat-model gemma4:12b-it-qat`.

## Serving answers (`xivlore serve`)

`xivlore serve` puts the same pipeline behind an HTTP API, with interactive
OpenAPI docs at `/docs`. Running it as a boot-time service, and everything
else about the production setup, is covered in
[docs/deployment.md](docs/deployment.md):

```sh
uv run xivlore serve                 # http://127.0.0.1:8000
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Who leads the Crystarium?"}'
```

`POST /ask` takes `question` plus optional `k`, `search`, `rag` (false asks
the model alone), and `temperature`; it returns the answer with the cited
passages. Answers sample at temperature 0.2 by default: low variance suits
grounded factual answers, while the eval keeps temperature 0 so its runs are
reproducible. `GET /health` reports the loaded index. The server binds to
localhost by default; the game text it serves is not licensed for public
hosting.

## Training pairs (`xivlore qa`)

`xivlore qa` has the local model write question/answer pairs from the corpus,
as training data for fine-tuning:

```sh
uv run xivlore qa --limit 10000      # a seeded sample; omit for all ~71k passages
```

One JSONL record per passage lands in `.cache/qa/pairs.jsonl`, keeping the
passage's ids so every training example can be traced to its source (and eval
questions can later be split into trained-on versus held out). Runs resume:
recorded passages are skipped, so an interrupted run continues where it left
off. The pairs quote game text, so the file stays under `.cache/`.

## Fine-tuning data (`xivlore sft`)

`xivlore sft` turns the generated pairs into chat-format JSONL that supervised
fine-tuning trainers (TRL, axolotl, unsloth) accept directly:

```sh
uv run xivlore sft                   # --holdout 0.1 --seed 0 by default
```

Each pair becomes a `messages` list of system, user, and assistant turns, with
the same system prompt the no-retrieval path uses at inference. Pairs that
refer vaguely to "this passage" or "the speaker" are dropped — they make no
sense without the passage in front of the model.

The examples are split into `.cache/sft/train.jsonl` and `holdout.jsonl` **by
passage**, not by pair: all pairs from one passage land on the same side, and
every example keeps its `chunk_id`. That makes the holdout honest (the model
cannot see a held-out passage through a sibling pair) and lets eval results be
split into trained-on versus held-out sources afterwards. Like the pairs, the
files quote game text and stay under `.cache/`.

## Refusal pairs (`xivlore refusals`)

Training only on confident answers teaches the model to always answer: the
eval's "not in the game" refusals collapsed from 4/4 (base) to 0/4 after
tuning. `xivlore refusals` writes the antidote — questions in the same
register, about the corpus's own people and places, asking for trivia the
game never states (a favourite food, a birthday, a pet's name), each answered
with a refusal:

```sh
uv run xivlore refusals              # --limit 1000 --seed 1 by default
```

The generator model writes the questions one passage at a time, a keyword
search against the index drops any question one passage can probably answer,
and the refusal answers rotate through a pool of phrasings so the habit is
learned rather than a sentence. The result lands in
`.cache/sft/refusals.jsonl`, deliberately separate from `train.jsonl`: pass
it to the trainer with `--mix`, and the recall split stays untouched.

## Fine-tuning (`train/`)

`train/` holds a separate uv project that QLoRA-tunes Gemma 4 E4B on the
formatted pairs — separate because unsloth runs on Python 3.13 at most, while
xivlore itself is on 3.14. From the repository root:

```sh
uv run --project train train/qlora.py --max-steps 60   # smoke run first
uv run --project train train/qlora.py --mix .cache/sft/refusals.jsonl  # full epoch
```

The recipe is unsloth's Gemma 4 text setup: the instruct model in 4-bit (QLoRA
fits in ~10 GB of VRAM), LoRA rank 16 on the language layers only, loss on the
assistant turns only, and the refusal pairs mixed in — without them the tuned
model stops saying "the game text doesn't say" (see `xivlore refusals`). The
adapter and the GGUF export land under `.cache/train/` — they distill game
text, so they stay out of git like everything derived from the corpus. The
script's final output is the `ollama create` command that registers the tuned
model; after that, every command takes it via `--chat-model xivlore-e4b`,
which is how base and tuned get compared with and without retrieval. Unload
the model Ollama is holding (`ollama stop <model>`) before training: a
resident model leaves too little VRAM and the load is refused.

## Memorization check (`xivlore recall`)

After fine-tuning, `xivlore recall --chat-model <tuned>` quizzes the model
bare — no retrieval, temperature 0, the same system prompt it trained with —
on a seeded sample from each side of the `sft` split, and grades both sides
the same way (a reply must echo half the reference answer's content words).
Because the split is by passage, the gap between the trained-on and held-out
pass rates measures what training actually pushed into the weights, as
opposed to style it would reproduce anywhere. The full transcript lands under
`.cache/eval/`.

## Tests

```sh
uv run pytest
```
