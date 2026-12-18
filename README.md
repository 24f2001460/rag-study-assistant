# RAG Study Assistant

Upload your notes or lecture PDFs and ask questions about them. Every answer comes with the exact passages it was taken from, so you can check it.

![Chat screen with an answer and its sources](docs/screenshot.png)

## What it does

- **Upload** PDF, TXT or Markdown files. Text is split into overlapping chunks, keeping page numbers for PDFs.
- **Hybrid search.** Each question is matched two ways: vector similarity (FAISS) and keyword search (BM25). The two rankings are merged with Reciprocal Rank Fusion, so exact terms like "MC/DC" and loosely worded questions both find the right passage.
- **Cited answers.** The top chunks go to an LLM with numbered sources, and the model has to cite them like `[1]`. Click a citation in the UI to see the passage.
- **Works without an API key.** If no LLM is set up, or the LLM call fails, the app picks the best matching sentences from the sources instead of failing.
- **Any OpenAI-compatible LLM.** Groq by default. OpenAI, Together or a local Ollama work by changing two environment variables.
- **Measured retrieval.** A small labelled question set checks that search finds the right document, and CI fails if quality drops.

## How it works

```mermaid
flowchart LR
    A[PDF / TXT / MD] --> B[Split into chunks<br/>800 chars, 150 overlap]
    B --> C[Embeddings]
    B --> D[BM25 index]
    C --> E[FAISS index]
    Q[Question] --> E
    Q --> D
    E --> F[Reciprocal Rank Fusion]
    D --> F
    F --> G[Top-k chunks]
    G --> H{LLM key set?}
    H -- yes --> I[LLM answer with citations]
    H -- no / error --> J[Best matching sentences]
```

## Run it

```bash
git clone https://github.com/24f2001460/rag-study-assistant.git
cd rag-study-assistant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env  (then add LLM_API_KEY, optional)
uvicorn app.main:app --reload
```

Open http://localhost:8000. Three sample notes (optimizers, logic coverage, REST APIs) are loaded on first start, so you can try it straight away. API docs are at http://localhost:8000/docs.

**With Docker**

```bash
docker build -t rag-study-assistant .
docker run -p 8000:8000 -e LLM_API_KEY=your_key rag-study-assistant
```

**Better search with real embeddings.** The default `hashing` embedder needs no download, which keeps tests and CI fast. For semantic search:

```bash
pip install -r requirements-embeddings.txt
EMBEDDER=sentence-transformers uvicorn app.main:app
```

## Settings

Set these in a `.env` file in the project folder (it is loaded automatically) or as environment variables.

| Variable | Default | What it does |
|---|---|---|
| `LLM_API_KEY` | empty | Key for the chat API (free Groq key: console.groq.com/keys). Empty means no LLM: answers are quoted from sources. |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any OpenAI-compatible endpoint, e.g. `http://localhost:11434/v1` for Ollama |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Model name for that endpoint (see Groq's current model list) |
| `EMBEDDER` | `hashing` | `hashing` or `sentence-transformers` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Chunk length and overlap in characters |
| `TOP_K` | `4` | Chunks sent to the LLM per question |
| `DATA_DIR` | `data` | Where the index is saved |
| `SEED_SAMPLE_DOCS` | `true` | Load the sample notes when the index is empty |

## API

| Method | Path | |
|---|---|---|
| `GET` | `/health` | Status, document and chunk counts, embedder and model |
| `GET` | `/api/documents` | List uploaded documents |
| `POST` | `/api/documents` | Upload one or more files (`multipart/form-data`, field `files`) |
| `DELETE` | `/api/documents/{id}` | Remove a document and its chunks |
| `POST` | `/api/ask` | `{"question": "...", "top_k": 4}` returns the answer, mode and sources |

```bash
curl -X POST localhost:8000/api/ask -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between RACC and CACC?"}'
```

## Evaluation

`eval/questions.jsonl` has 12 questions, each labelled with the document that holds the answer.

```bash
python -m eval.eval_retrieval --compare
```

Result with the default `hashing` embedder on the sample notes (15 chunks):

| Method | hit@3 | MRR |
|---|---|---|
| Vector only | 1.000 | 0.958 |
| Keyword only (BM25) | 1.000 | 1.000 |
| Hybrid (RRF) | 1.000 | 1.000 |

This is a small set on three short documents, so treat it as a regression check, not a benchmark. CI runs it on every push and fails below a 0.9 hit rate.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

23 tests cover chunking, PDF page numbers, saving and reloading the index, deleting documents, the API, and the LLM path. The LLM is replaced with a mock transport, so tests need no key and no network.

## Project layout

```
app/
  config.py      settings from environment variables
  ingest.py      file reading and chunking
  embeddings.py  hashing and sentence-transformers embedders
  store.py       FAISS + BM25 index, RRF search, saved to disk
  llm.py         prompt, OpenAI-compatible client, extractive fallback
  main.py        FastAPI routes
static/          chat UI (plain HTML and JavaScript)
sample_docs/     notes loaded on first start
eval/            labelled questions and the retrieval check
tests/           pytest suite
```

## Limits and next steps

- Scanned PDFs have no text layer and need OCR first.
- The index is a flat FAISS index kept in memory, fine for a few thousand chunks. A larger corpus would need an approximate index or a vector database.
- Next: streaming answers, a re-ranking step, and answer-level evaluation (does the answer match the source, not just the retrieval).

## License

MIT
