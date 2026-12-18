import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import load_settings
from app.main import create_app


def client_for(tmp_path, api_key="", transport=None, seed=True):
    settings = load_settings(data_dir=tmp_path, llm_api_key=api_key, seed_samples=seed, embedder="hashing")
    return TestClient(create_app(settings, llm_transport=transport))


def test_health_and_seeded_docs(tmp_path):
    with client_for(tmp_path) as c:
        health = c.get("/health").json()
        assert health["status"] == "ok"
        assert health["documents"] == 3
        assert health["llm"] is None


def test_ask_without_llm_quotes_sources(tmp_path):
    with client_for(tmp_path) as c:
        res = c.post("/api/ask", json={"question": "What does Adam combine?"}).json()
        assert res["mode"] == "extractive"
        assert res["sources"][0]["source"] == "optimizers.md"
        assert "[1]" in res["answer"]


def test_upload_ask_and_delete(tmp_path):
    with client_for(tmp_path, seed=False) as c:
        files = {"files": ("dbms.txt", b"A primary key uniquely identifies each row in a table. It cannot be NULL.", "text/plain")}
        up = c.post("/api/documents", files=files)
        assert up.status_code == 201
        doc_id = up.json()["added"][0]["id"]

        res = c.post("/api/ask", json={"question": "What does a primary key do?"}).json()
        assert res["sources"][0]["source"] == "dbms.txt"

        assert c.delete(f"/api/documents/{doc_id}").status_code == 200
        assert c.get("/api/documents").json() == []
        assert c.delete(f"/api/documents/{doc_id}").status_code == 404


def test_bad_file_type_is_rejected(tmp_path):
    with client_for(tmp_path, seed=False) as c:
        r = c.post("/api/documents", files={"files": ("a.docx", b"x", "application/octet-stream")})
        assert r.status_code == 422


def test_empty_question_is_rejected(tmp_path):
    with client_for(tmp_path) as c:
        assert c.post("/api/ask", json={"question": ""}).status_code == 422


def test_llm_gets_numbered_sources(tmp_path):
    seen = {}

    def handler(request: httpx.Request):
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "Adam mixes momentum with RMSProp [1]."}}]})

    with client_for(tmp_path, api_key="test-key", transport=httpx.MockTransport(handler)) as c:
        res = c.post("/api/ask", json={"question": "What does Adam combine?", "top_k": 2}).json()

    assert res["mode"] == "llm"
    assert res["answer"] == "Adam mixes momentum with RMSProp [1]."
    assert seen["auth"] == "Bearer test-key"
    prompt = seen["body"]["messages"][1]["content"]
    assert "[1] (optimizers.md)" in prompt and "[2]" in prompt and "[3]" not in prompt


@pytest.mark.parametrize("status", [500, 429])
def test_llm_failure_falls_back(tmp_path, status):
    transport = httpx.MockTransport(lambda r: httpx.Response(status, json={"error": "nope"}))
    with client_for(tmp_path, api_key="k", transport=transport) as c:
        res = c.post("/api/ask", json={"question": "What does Adam combine?"}).json()
    assert res["mode"] == "extractive"
    assert "didn't respond" in res["note"]


def test_ui_is_served(tmp_path):
    with client_for(tmp_path) as c:
        r = c.get("/")
        assert r.status_code == 200 and "RAG Study Assistant" in r.text
