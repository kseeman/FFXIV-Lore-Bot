import pytest
from conftest import fake_embed
from fastapi.testclient import TestClient

from xivlore.rag.index import build_index
from xivlore.rag.ollama import OllamaError
from xivlore.server import create_app


@pytest.fixture
def client(dist_dir, tmp_path):
    build_index(dist_dir, tmp_path / "index", embed=fake_embed)

    def chat(messages, temperature=None):
        chat.calls.append((messages, temperature))
        return "It is currency. [1]" if "Excerpts:" in messages[-1]["content"] else "No idea."

    chat.calls = []
    app = create_app(tmp_path / "index", dist_dir, chat=chat, embed=fake_embed)
    client = TestClient(app)
    client.chat = chat
    return client


def test_ask_answers_with_sources(client):
    response = client.post("/ask", json={"question": "What is gil?", "k": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "It is currency. [1]"
    assert body["search"] == "hybrid"
    (source,) = body["sources"]
    assert source == {"n": 1, "id": "Item/1/Description", "title": "Gil",
                      "score": source["score"]}


def test_ask_samples_at_the_default_temperature(client):
    client.post("/ask", json={"question": "What is gil?"})
    ((_, temperature),) = client.chat.calls
    assert temperature == 0.2
    client.post("/ask", json={"question": "What is gil?", "temperature": 0.0})
    assert client.chat.calls[-1][1] == 0.0


def test_ask_without_rag_cites_nothing(client):
    body = client.post("/ask", json={"question": "What is gil?", "rag": False}).json()
    assert body == {"answer": "No idea.", "sources": [], "search": None}


def test_ask_rejects_bad_requests(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "Q?", "search": "psychic"}).status_code == 422
    assert client.post("/ask", json={"question": "Q?", "k": 0}).status_code == 422
    assert client.post("/ask", json={"question": "Q?", "temperature": 3}).status_code == 422


def test_ask_maps_ollama_failure_to_503(dist_dir, tmp_path):
    build_index(dist_dir, tmp_path / "index", embed=fake_embed)

    def chat(messages, temperature=None):
        raise OllamaError("cannot reach Ollama")

    app = create_app(tmp_path / "index", dist_dir, chat=chat, embed=fake_embed)
    response = TestClient(app).post("/ask", json={"question": "What is gil?"})
    assert response.status_code == 503
    assert "Ollama" in response.json()["detail"]


def test_root_serves_the_chat_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "XIVLORE" in response.text and "/ask" in response.text


def test_health_reports_the_index(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] == 3
    assert body["embed_model"] == "embeddinggemma"


def test_health_reports_a_chosen_chat_model(dist_dir, tmp_path):
    build_index(dist_dir, tmp_path / "index", embed=fake_embed)
    app = create_app(tmp_path / "index", dist_dir, chat=lambda m, temperature=None: "",
                     embed=fake_embed, chat_model="xivlore-e4b")
    body = TestClient(app).get("/health").json()
    assert body["chat_model"] == "xivlore-e4b"


def test_missing_index_fails_at_startup(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_app(tmp_path / "nope", tmp_path)


def test_ask_reranks_by_default_and_stops_when_told(dist_dir, tmp_path):
    build_index(dist_dir, tmp_path / "index", embed=fake_embed)
    reranks = []

    def rerank(question, texts):
        reranks.append(len(texts))
        return [float(n) for n in range(len(texts))]

    app = create_app(tmp_path / "index", dist_dir, embed=fake_embed,
                     chat=lambda messages, temperature=None: "Grounded. [1]",
                     rerank=rerank)
    client = TestClient(app)

    body = client.post("/ask", json={"question": "What is gil?", "k": 1}).json()
    assert reranks == [3]  # on by default (ADR 0010)
    assert len(body["sources"]) == 1

    client.post("/ask", json={"question": "What is gil?", "k": 1,
                              "rerank": False})
    assert reranks == [3]  # opting out stays first-stage only
