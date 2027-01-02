from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from app.evaluation import benchmark_search as bench
from app.retrieval import vector_search as search


def test_elapsed_ms_and_return_value(monkeypatch):
    clock = Mock(side_effect=[1.0, 1.125])
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=clock))
    assert bench.measure_latency(pow, 2, exp=3) == (8, 125.0)


def test_percentiles():
    assert bench.summarize_latency([5, 1, 2, 4, 3]) == pytest.approx(
        dict(mean=3, p50=3, p95=4.8, p99=4.96, max=5)
    )


def test_query_vector_reused_and_totals_independent(monkeypatch):
    model, conn, matrix, metadata = object(), object(), object(), []
    vector = np.ones(2)
    timer = Mock(side_effect=[(vector, 1), ([], 2), ([], 3), ([], 4), ([], 5)])
    monkeypatch.setattr(bench, "measure_latency", timer)
    times = bench.benchmark_question("금리", model, matrix, metadata, conn, 3)
    assert times == dict(embedding=1, numpy_search=2, pgvector_search=3,
                         numpy_total=4, pgvector_total=5)
    calls = timer.call_args_list
    assert calls[0].args == (bench.embed_query, "금리", model)
    assert calls[1].args[1] is calls[2].args[2] is vector
    assert calls[3].args == (bench.numpy_search_top_k, "금리", model, matrix, metadata, 3)
    assert calls[4].args == (bench.pgvector_search_top_k, "금리", model, conn, 3)


def test_summary_excludes_warmup(monkeypatch):
    monkeypatch.setattr(bench, "WARMUP_ROUNDS", 1)
    monkeypatch.setattr(bench, "REPEAT_ROUNDS", 2)
    names = ("embedding", "numpy_search", "pgvector_search", "numpy_total", "pgvector_total")
    fake = Mock(side_effect=[dict.fromkeys(names, t) for t in (99, 99, 1, 2, 3, 4)])
    monkeypatch.setattr(bench, "benchmark_question", fake)
    result = bench.run_benchmark([{"question": "a"}, {"question": "b"}],
                                 None, None, [], None, 5)
    assert fake.call_count == 6
    assert result["sample_count"] == 4 and result["top_k"] == 5
    assert result["metrics"] == dict.fromkeys(names, bench.summarize_latency([1, 2, 3, 4]))


def test_summary_column_order(capsys):
    stats = dict(mean=2, p50=1, p95=3, p99=4, max=5)
    bench.print_summary(dict(top_k=5, sample_count=200, metrics={"embedding": stats}))
    out = capsys.readouterr().out
    assert "Top-5" in out and "200" in out
    row = next(line for line in out.splitlines() if line.startswith("embedding"))
    assert list(map(float, row.split()[1:])) == [2, 1, 3, 4, 5]


@pytest.mark.parametrize("k", [1, 3, 5])
def test_vector_only_matches_text_search(k):
    vectors = np.array([[0, 1], [1, 0], [1, 0]], dtype=np.float32)
    metadata = [{"embedding_index": i} for i in range(3)]
    model = Mock()
    model.encode.return_value = vectors[1]
    direct = search.search_by_vector(vectors[1], vectors, metadata, k)
    assert [r["embedding_index"] for r in direct] == [1, 2, 0][:k]
    assert search.search_top_k("금리", model, vectors, metadata, k) == direct
