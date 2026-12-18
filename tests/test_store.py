from pathlib import Path

from app.embeddings import HashingEmbedder
from app.ingest import make_chunks
from app.llm import NOT_FOUND, extractive_answer
from app.store import Store

DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


def load(tmp_path) -> Store:
    store = Store(tmp_path, HashingEmbedder())
    for p in sorted(DOCS.glob("*.md")):
        store.add(make_chunks(p.name, p.read_bytes()))
    return store


def test_search_finds_the_right_document(tmp_path):
    store = load(tmp_path)
    top, _ = store.search("What does Adam combine?", k=3)[0]
    assert top["source"] == "optimizers.md"
    top, _ = store.search("Which HTTP methods are idempotent?", k=3)[0]
    assert top["source"] == "rest_apis.md"


def test_adding_twice_does_not_duplicate(tmp_path):
    store = load(tmp_path)
    before = len(store.chunks)
    p = DOCS / "optimizers.md"
    assert store.add(make_chunks(p.name, p.read_bytes())) == 0
    assert len(store.chunks) == before


def test_store_is_saved_and_reloaded(tmp_path):
    store = load(tmp_path)
    again = Store(tmp_path, HashingEmbedder())
    assert len(again.chunks) == len(store.chunks)
    assert again.search("What is MC/DC?", 1)[0][0]["source"] == "logic_coverage.md"


def test_delete_removes_document(tmp_path):
    store = load(tmp_path)
    doc_id = next(d["id"] for d in store.documents() if d["source"] == "rest_apis.md")
    assert store.delete(doc_id)
    assert all(c["source"] != "rest_apis.md" for c in store.chunks)
    assert store.index.ntotal == len(store.chunks)
    assert not store.delete(doc_id)


def test_empty_store_returns_nothing(tmp_path):
    assert Store(tmp_path, HashingEmbedder()).search("anything") == []


def test_extractive_answer_cites_sources(tmp_path):
    store = load(tmp_path)
    hits = store.search("What does Adam combine?", 3)
    answer = extractive_answer("What does Adam combine?", hits)
    assert "momentum and RMSProp" in answer
    assert "[1]" in answer


def test_extractive_answer_when_nothing_matches():
    assert extractive_answer("zebra", [({"text": "Nothing related here at all."}, 0.1)]) == NOT_FOUND
