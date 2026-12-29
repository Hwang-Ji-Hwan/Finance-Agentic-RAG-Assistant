from types import SimpleNamespace

import pytest

from app.evaluation import evaluate_search as ev


def evidence(text, doc="A", page=1):
    return {"document_id": doc, "page_number": page, "text": text}


def question(*texts):
    return {"question_id": "Q", "question": "금리?", "evidence": [evidence(t) for t in texts]}


def ranked(*texts):
    return [dict(evidence(text), rank=i, score=1 / i) for i, text in enumerate(texts, 1)]


@pytest.mark.parametrize("target,expected", [
    (evidence("가산 금리"), True), (evidence("금리", doc="B"), False),
    (evidence("금리", page=2), False), (evidence(" "), False),
    (evidence("가산금리의 정의"), False),
])
def test_match_evidence(target, expected):
    assert ev.match_evidence(evidence("가산\n금리"), target) is expected


@pytest.mark.parametrize("texts,hits,first,rr", [
    ([], 0, None, 0), (["복리"], 0, None, 0),
    (["복리", "가산", "가산"], 1, 2, 0.5),
    (["가산", "고정"], 2, 1, 1),
    (["복리", "단리", "고정"], 1, 3, 1 / 3),
])
def test_question_metrics(texts, hits, first, rr):
    stats = ev.evaluate_question(question("가산", "고정"), ranked(*texts))
    assert stats["hit_count"] == hits
    assert stats["recall"] == hits / 2
    assert stats["first_hit_rank"] == first
    assert stats["reciprocal_rank"] == pytest.approx(rr)


def test_no_evidence():
    assert ev.evaluate_question(question(), ranked("단리")) is None


def test_macro_metrics_and_timings(monkeypatch, capsys):
    clock = iter([0, .001, 1, 1.002, 2, 2.006])
    monkeypatch.setattr(ev, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    monkeypatch.setattr(ev, "search_top_k", lambda *args: ranked("복리", "가산"))
    out = ev.evaluate_search([question("가산"), question("고정", "가산"), question()],
                             None, None, [], top_k=2)
    assert out["evaluated_questions"] == 2 and out["total_questions"] == 3
    assert out["recall_at_k"] == .75
    assert out["mrr_at_k"] == .5
    assert out["mean_latency_ms"] == pytest.approx(3)
    assert [r["latency_ms"] for r in out["details"]] == pytest.approx([1, 2])
