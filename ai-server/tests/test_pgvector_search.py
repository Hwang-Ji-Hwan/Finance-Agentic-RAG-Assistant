"""Run live search cases with RUN_POSTGRES_TESTS=1."""

import json
import os
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest

from app.retrieval import pgvector_search as pg


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k(k):
    with pytest.raises(ValueError, match="top_k"):
        pg.search_by_vector(None, np.ones(384), k)


def test_blank_query():
    with pytest.raises(ValueError, match="질문이 비어"):
        pg.search_top_k("  ", Mock(), None)


def test_query_embedding_and_limit(monkeypatch):
    model, conn = Mock(), Mock()
    vector = np.eye(1, 384, dtype=np.float32)[0]
    model.encode.return_value = vector
    search = Mock(return_value=[{"rank": 1}])
    monkeypatch.setattr(pg, "search_by_vector", search)
    assert pg.search_top_k("금리", model, conn, 3) == search.return_value
    assert model.encode.call_args.args == ("query: 금리",)
    assert model.encode.call_args.kwargs["normalize_embeddings"]
    search.assert_called_once_with(conn, vector, 3)


@pytest.fixture
def index():
    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip("requires local PostgreSQL")
    key = uuid4().hex
    x, y = np.eye(2, 384, dtype=np.float32)
    with pg.get_connection() as conn, conn.transaction(force_rollback=True):
        doc = conn.execute("""
            INSERT INTO app.documents(document_id,title,source_url,file_name,page_count)
            VALUES (%s,'경제','https://example.org','test.pdf',4) RETURNING id
        """, (key,)).fetchone()[0]
        for i, vector in [(2, x), (3, -x), (0, y), (1, x)]:
            chunk = conn.execute("""
                INSERT INTO ai.document_chunks
                    (document_uuid,chunk_id,page_number,start_offset,end_offset,content)
                VALUES (%s,%s,%s,0,2,'금리') RETURNING id
            """, (doc, f"{key}:{i+1}:0", i+1)).fetchone()[0]
            conn.execute("""
                INSERT INTO ai.document_embeddings
                    (chunk_uuid,model_name,model_version,embedding_index,embedding)
                VALUES (%s,%s,'v1',%s,%s)
            """, (chunk, key, i, vector))
        yield conn, key, x


@pytest.mark.parametrize("k", [1, 3, 5])
def test_ranking_and_metadata(index, k):
    conn, key, x = index
    rows = pg.search_by_vector(conn, x, k, key, "v1")
    assert [r["embedding_index"] for r in rows] == [1, 2, 0, 3][:k]
    assert [r["score"] for r in rows] == [1, 1, 0, -1][:k]
    assert [r["rank"] for r in rows] == [1, 2, 3, 4][:k]
    assert rows[0] == dict(document_id=key, title="경제", source_url="https://example.org",
                           chunk_id=f"{key}:2:0", page_number=2, start=0, end=2,
                           text="금리", embedding_index=1, rank=1, score=1.0)
    json.dumps(rows, allow_nan=False)


def test_model_and_version_filters(index):
    conn, key, x = index
    assert pg.search_by_vector(conn, x, 5, key, "v2") == []
    assert pg.search_by_vector(conn, x, 5, key + "-other", "v1") == []
