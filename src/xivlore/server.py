"""Serve lore answers over HTTP: the retrieval pipeline behind an API endpoint.

``POST /ask`` answers a question through the same path as ``xivlore ask``:
retrieve passages, have the local model answer from them with citations. The
root serves a single-file chat page over that endpoint; the interactive
OpenAPI docs live at ``/docs``.

Sampling: answers default to temperature 0.2 — low variance suits grounded,
factual answers, while leaving the phrasing less stilted than greedy decoding.
Requests may override it (0 gives the eval's reproducible decoding; higher
trades precision for colour). The index is loaded once at startup; each request
embeds only the question, and the embedder is unloaded afterwards so the chat
model keeps the GPU.
"""

from functools import partial
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from xivlore.cli import DEFAULT_INDEX, DEFAULT_OUT
from xivlore.rag import DEFAULT_SEARCH, ollama
from xivlore.rag.answer import ask
from xivlore.rag.index import Embed, Index
from xivlore.rag.rerank import Rerank

DEFAULT_TEMPERATURE = 0.2


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000,
                          examples=["Who leads the Crystarium?"])
    k: int = Field(8, ge=1, le=50, description="passages to retrieve")
    # Must spell out SEARCH_MODES: Literal cannot unpack a tuple variable.
    search: Literal["vector", "keyword", "hybrid"] = DEFAULT_SEARCH
    rag: bool = Field(True, description="false asks the model alone, uncited")
    rerank: bool = Field(True, description="cross-encode the candidates before"
                                           " answering (slower, more precise; ADR 0010)")
    temperature: float = Field(DEFAULT_TEMPERATURE, ge=0.0, le=2.0)


class Source(BaseModel):
    n: int
    id: str
    title: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    search: str | None


def create_app(
    index_dir: Path = DEFAULT_INDEX,
    dist_dir: Path = DEFAULT_OUT,
    chat=None,
    embed: Embed = ollama.embed_and_unload,
    chat_model: str = ollama.CHAT_MODEL,
    rerank: Rerank | None = None,
) -> FastAPI:
    """The API over the index in ``index_dir``; raises if there is none."""
    if chat is None:
        chat = partial(ollama.chat, model=chat_model)
    index = Index(index_dir)
    reranker = {"scores": rerank}

    def reranking() -> Rerank:
        # Built on first use: requests that never rerank never load the model.
        if reranker["scores"] is None:
            from xivlore.rag.rerank import Reranker

            reranker["scores"] = Reranker().scores
        return reranker["scores"]
    stale = (dist_dir / "manifest.json").exists() and index.is_stale(dist_dir)
    app = FastAPI(
        title="xivlore",
        description="Final Fantasy XIV lore answers, grounded in game text.",
        version="0.1.0",
    )

    page = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")

    @app.get("/", include_in_schema=False)
    def root() -> HTMLResponse:
        # A single-file chat page over POST /ask; the API docs stay at /docs.
        return HTMLResponse(page)

    @app.get("/health")
    def health() -> dict:
        return {"status": "stale index; run `xivlore index`" if stale else "ok",
                "chunks": index.meta["chunks"],
                "embed_model": index.meta["embed_model"],
                "chat_model": chat_model,
                "indexed_at": index.meta["built_at"]}

    @app.post("/ask")
    def ask_question(body: AskRequest) -> AskResponse:
        def sampled_chat(messages: list[dict]) -> str:
            return chat(messages, temperature=body.temperature)

        try:
            answer = ask(body.question, index if body.rag else None, k=body.k,
                         chat=sampled_chat, embed=embed, search=body.search,
                         rerank=reranking() if body.rag and body.rerank else None)
        except ollama.OllamaError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        return AskResponse(
            answer=answer.text,
            sources=[Source(n=n, id=chunk.id, title=chunk.title, score=score)
                     for n, (chunk, score) in enumerate(answer.passages, 1)],
            search=body.search if body.rag else None,
        )

    return app
