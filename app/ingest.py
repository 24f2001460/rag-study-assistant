"""Read uploaded files and split them into overlapping chunks."""

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".pdf", ".txt", ".md"}


@dataclass
class Chunk:
    id: str
    doc_id: str
    source: str
    page: int | None
    text: str


def read_pages(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return (page_number, text) pairs. Text files count as one page with no number."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{ext}'. Upload a PDF, TXT or MD file.")
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    return [(None, data.decode("utf-8", errors="replace"))]


def _word_tail(text: str, n: int) -> str:
    """Last ~n characters of text, starting at a word boundary."""
    if n <= 0 or len(text) <= n:
        return text if n > 0 else ""
    tail = text[-n:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail


def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Pack paragraphs (or sentences of long paragraphs) into chunks of about `size`
    characters. Each new chunk starts with the last `overlap` characters of the one
    before, so an answer that spans a boundary is not lost."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = re.sub(r"[ \t]+", " ", text.replace("\r", ""))
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    pieces: list[str] = []
    for p in paragraphs:
        if len(p) <= size:
            pieces.append(p)
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", p):
            while len(sentence) > size:  # one huge sentence: cut it
                pieces.append(sentence[:size])
                sentence = sentence[size - overlap :]
            if sentence:
                pieces.append(sentence)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 1 + len(piece) > size:
            chunks.append(current)
            tail = _word_tail(current, overlap)
            current = f"{tail}\n{piece}".strip()
        else:
            current = f"{current}\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def make_chunks(filename: str, data: bytes, size: int = 800, overlap: int = 150) -> list[Chunk]:
    doc_id = hashlib.sha1(filename.encode() + b"\0" + data).hexdigest()[:12]
    chunks: list[Chunk] = []
    for page, text in read_pages(filename, data):
        for piece in split_text(text, size, overlap):
            chunks.append(Chunk(f"{doc_id}-{len(chunks)}", doc_id, filename, page, piece))
    if not chunks:
        raise ValueError(f"No text found in '{filename}'. Scanned PDFs need OCR first.")
    return chunks
