import json

import pytest

from app.evaluation import analyze_chunks as analysis


def chunk(doc, page, text):
    return {"document_id": doc, "page_number": page, "text": text}


def test_build_chunks(tmp_path, monkeypatch):
    # chunk_page 실습을 마치기 전에도 파일 처리 로직만 검증한다.
    monkeypatch.setattr(analysis, "chunk_page", lambda page: [page, page])
    paths = [tmp_path / name for name in ("a.jsonl", "b.jsonl")]
    a, b = chunk("A", 1, " 금리 "), chunk("B", 1, "단리")
    for path, rows in zip(paths, [[a, chunk("A", 2, " \n")], [b]]):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert analysis.build_chunks(paths) == ([a, a, b, b], 6)


def test_save_chunks(tmp_path):
    output = tmp_path / "nested" / "chunks.jsonl"
    rows = [chunk("A", 1, "단리\n공식"), chunk("B", 2, "금리")]
    analysis.save_chunks(rows, output)
    analysis.save_chunks(rows, output)
    text = output.read_text(encoding="utf-8")
    assert "단리" in text
    assert list(map(json.loads, text.splitlines())) == rows


def test_summarize():
    rows = [chunk("A", 1, "abcd"), chunk("A", 1, "de"), chunk("B", 1, "xy")]
    stats = analysis.summarize(rows, 7, short_limit=4)
    assert stats["by_document"] == {"A": 2, "B": 1}
    assert stats["pages"] == 2
    assert stats["count"] == 3
    assert stats["min_length"] == stats["median_length"] == 2
    assert stats["max_length"] == 4
    assert stats["mean_length"] == pytest.approx(8 / 3)
    assert stats["short_pct"] == pytest.approx(200 / 3)
    assert stats["overlap_pct"] == pytest.approx(100 / 7)


def test_summarize_empty():
    stats = analysis.summarize([], 0)
    assert stats["by_document"] == {}
    for key in ("pages", "count", "min_length", "max_length", "mean_length",
                "median_length", "short_pct", "overlap_pct"):
        assert stats[key] == 0


def test_evidence_coverage():
    a = chunk("A", 1, "단리\n공식")
    rows = [a, a, chunk("A", 1, "예시"), chunk("B", 1, "금리"), chunk("A", 2, "복리")]
    questions = [{"evidence": [chunk("A", 1, "단 리 공식"), chunk("A", 1, "공식예시")]},
                 {"evidence": [chunk("A", 1, "금리"), chunk("A", 1, "복리")]},
                 {"evidence": [a]}, {"evidence": []}]
    assert analysis.evidence_coverage(rows, questions) == (2, 5)


def test_evidence_coverage_empty():
    assert analysis.evidence_coverage([], [{"evidence": []}]) == (0, 0)
