import json
from unittest.mock import Mock

import numpy as np
import pytest

from app.retrieval import vector_search as search


@pytest.fixture
def index():
    vectors = np.array([[0, 1], [1, 0], [1, 0], [-1, 0]], dtype=np.float32)
    metadata = [{"embedding_index": i} for i in range(len(vectors))]
    model = Mock()
    model.encode.return_value = vectors[1]
    return model, vectors, metadata


@pytest.mark.parametrize("case", ["valid", "empty", "count", "order", "norm", "nan"])
def test_load_index(tmp_path, index, case):
    _, vectors, rows = index
    if case == "empty":
        vectors, rows = vectors[:0], []
    elif case == "count":
        rows.pop()
    elif case == "order":
        rows.reverse()
    elif case == "norm":
        vectors[0] *= 2
    elif case == "nan":
        vectors[0, 0] = np.nan
    np.save(tmp_path / "embeddings.npy", vectors)
    (tmp_path / "metadata.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    if case == "valid":
        matrix, metadata = search.load_index(tmp_path)
        np.testing.assert_array_equal(matrix, vectors)
        assert metadata == rows
    else:
        with pytest.raises(ValueError):
            search.load_index(tmp_path)


def test_cosine(index):
    _, vectors, _ = index
    scores = search.cosine_similarity(vectors[1], vectors)
    np.testing.assert_allclose(scores, [0, 1, 1, -1])


@pytest.mark.parametrize("query", [[0, 0], [1, 1], [1, 0, 0], [[1, 0]]])
def test_invalid_query_vector(index, query):
    with pytest.raises(ValueError):
        search.cosine_similarity(np.array(query), index[1])


@pytest.mark.parametrize("k", [1, 3, 10])
def test_stable_rank_score_and_metadata(index, k):
    results = search.search_top_k("금리", *index, top_k=k)
    assert [r["embedding_index"] for r in results] == [1, 2, 0, 3][:k]
    assert [r["score"] for r in results] == [1, 1, 0, -1][:k]
    assert [r["rank"] for r in results] == [1, 2, 3, 4][:k]
    assert all("rank" not in row for row in index[2])
    json.dumps(results)


@pytest.mark.parametrize("k", [-1, 0])
def test_invalid_top_k(index, k):
    with pytest.raises(ValueError):
        search.search_top_k("금리", *index, top_k=k)


def test_metadata_mismatch(index):
    model, vectors, metadata = index
    with pytest.raises(ValueError):
        search.search_top_k("금리", model, vectors, metadata[:-1], top_k=1)


def test_blank_query(index):
    with pytest.raises(ValueError):
        search.search_top_k("  ", *index)
