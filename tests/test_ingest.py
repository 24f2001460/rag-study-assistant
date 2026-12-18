import io
import itertools

import pytest
from reportlab.pdfgen import canvas

from app.ingest import make_chunks, read_pages, split_text


def test_split_respects_size_and_keeps_all_words():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
    chunks = split_text(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 + 50 for c in chunks)
    for i in range(10):
        assert any(f"Paragraph {i}." in c for c in chunks)


def test_chunks_overlap():
    sentences = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = split_text(sentences, size=200, overlap=60)
    for a, b in itertools.pairwise(chunks):
        assert a[-30:].split()[-1] in b  # end of one chunk repeats at the start of the next


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text("hello", size=100, overlap=100)


def test_unsupported_type():
    with pytest.raises(ValueError, match="Unsupported"):
        read_pages("notes.docx", b"x")


def test_empty_file_is_rejected():
    with pytest.raises(ValueError, match="No text"):
        make_chunks("empty.txt", b"   \n\n  ")


def test_pdf_pages_are_numbered():
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    pdf.drawString(72, 720, "First page talks about momentum.")
    pdf.showPage()
    pdf.drawString(72, 720, "Second page talks about dropout.")
    pdf.save()
    chunks = make_chunks("lecture.pdf", buf.getvalue())
    assert [c.page for c in chunks] == [1, 2]
    assert "dropout" in chunks[1].text


def test_same_file_gets_same_doc_id():
    a = make_chunks("a.txt", b"Some text about gradients.")
    b = make_chunks("a.txt", b"Some text about gradients.")
    assert a[0].doc_id == b[0].doc_id
