import numpy as np
import pymupdf
import pytest


def test_pdf_text_roundtrip():
    with pymupdf.open() as document:
        document.new_page().insert_text((50, 50), "Finance RAG")
        data = document.tobytes()

    with pymupdf.open(stream=data, filetype="pdf") as document:
        assert document[0].get_text().strip() == "Finance RAG"


def test_cosine_similarity():
    a = np.array([3.0, 4.0])
    b = np.array([1.0, 0.0])
    score = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    assert score == pytest.approx(0.6)
