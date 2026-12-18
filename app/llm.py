"""Answer generation.

With an API key, the question and the retrieved chunks go to any OpenAI-compatible
chat API (Groq by default, also works with OpenAI, Together or a local Ollama).
Without a key, the app still works: it returns the best matching sentences.
"""

import re

import httpx

from .store import tokenize

SYSTEM_PROMPT = (
    "You are a study assistant. Answer the question using only the numbered sources. "
    "Cite every fact with its source number in square brackets, like [1] or [2]. "
    'If the sources do not contain the answer, say: "I couldn\'t find this in the uploaded documents." '
    "Keep the answer short and clear."
)
NOT_FOUND = "I couldn't find this in the uploaded documents."


def source_label(chunk: dict) -> str:
    return f"{chunk['source']}, page {chunk['page']}" if chunk.get("page") else chunk["source"]


def build_messages(question: str, hits: list[tuple[dict, float]]) -> list[dict]:
    context = "\n\n".join(f"[{n}] ({source_label(c)})\n{c['text']}" for n, (c, _) in enumerate(hits, 1))
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"},
    ]


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._http = httpx.Client(transport=transport, timeout=60)

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def answer(self, question: str, hits: list[tuple[dict, float]]) -> str:
        response = self._http.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": build_messages(question, hits), "temperature": 0.1},
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


def extractive_answer(question: str, hits: list[tuple[dict, float]], max_sentences: int = 2) -> str:
    """No-LLM fallback: the sentences that share the most words with the question."""
    wanted = set(tokenize(question))
    scored = []
    for n, (chunk, _) in enumerate(hits, 1):
        for position, sentence in enumerate(re.split(r"(?<=[.!?])\s+|\n+", chunk["text"])):
            sentence = sentence.strip(" #*-")
            overlap = len(wanted & set(tokenize(sentence)))
            if overlap and len(sentence) > 20:
                scored.append((overlap, -n, -position, sentence, n))
    if not scored:
        return NOT_FOUND
    top = sorted(scored, reverse=True)[:max_sentences]
    return " ".join(f"{sentence} [{n}]" for *_, sentence, n in top)
