"""STEP 9-C. Set RUN_POSTGRES_TESTS=1 to include live PostgreSQL checks."""

import csv
import json
import os
from datetime import date, timedelta
from uuid import uuid4

import numpy as np
import psycopg
import pytest

from app.ingestion import load_postgres as loader

postgres = pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_TESTS") != "1", reason="requires local pgvector DB"
)


@pytest.mark.parametrize("raw,expected", [
    ("2026-01", date(2026, 1, 1)),
    ("2026-01-15", date(2026, 1, 15)),
    ("", None),
])
def test_publication_date(raw, expected):
    assert loader.parse_published_date(raw) == expected


def test_download_midnight_korea():
    ts = loader.parse_downloaded_at("2026-12-19")
    assert ts.hour == 0 and ts.utcoffset() == timedelta(hours=9)
    assert ts.date() == date(2026, 12, 19)


@pytest.fixture
def sample(tmp_path):
    key = uuid4().hex
    doc = dict(document_id=key, title="금융", publisher="test", published_date="2026-01",
               source_url="https://example.org", file_name="test.pdf", page_count="1",
               license="test", downloaded_at="2026-12-19", file_hash=key)
    with (tmp_path / "sources.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(doc))
        writer.writeheader()
        writer.writerow(doc)
    config = dict(model_name=key, embedding_dim=384, normalized=True,
                  dtype="float32", chunk_count=2)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    chunks = [
        dict(document_id=key, chunk_id=f"{key}:1:{i}", page_number=1,
             start=i, end=i+2, text=text, embedding_index=i)
        for i, text in enumerate(["금리", "리율"])
    ]
    vectors = np.eye(2, 384, dtype=np.float32)
    return doc, chunks, vectors, config


def test_loader_files(tmp_path, sample):
    doc, _, _, config = sample
    assert loader.load_documents(tmp_path / "sources.csv") == [doc]
    assert loader.load_embedding_config(tmp_path / "config.json") == config


@postgres
def test_upsert_roundtrip_and_identity(sample):
    doc, chunks, vectors, config = sample
    key = doc["document_id"]
    with loader.get_connection() as conn, conn.transaction(force_rollback=True):
        with conn.cursor() as cur:
            for run in range(2):
                docs = loader.upsert_documents(cur, [doc])
                ids = loader.upsert_chunks(cur, chunks, docs)
                loader.upsert_embeddings(cur, chunks, vectors, ids, config["model_name"], "test")
                if run == 0:
                    original = docs, ids
                else:
                    assert (docs, ids) == original
                cur.execute("""
                    SELECT d.id,c.id,c.content,e.embedding_index,e.embedding
                    FROM app.documents d JOIN ai.document_chunks c ON c.document_uuid=d.id
                    JOIN ai.document_embeddings e ON e.chunk_uuid=c.id
                    WHERE d.document_id=%s ORDER BY e.embedding_index
                """, (key,))
                rows = cur.fetchall()
                assert len(rows) == 2
                for i, row in enumerate(rows):
                    assert row[:4] == (docs[key], ids[chunks[i]["chunk_id"]], chunks[i]["text"], i)
                    np.testing.assert_array_equal(row[4].to_numpy(), vectors[i])


@postgres
def test_main_rolls_back_failed_embedding(tmp_path, monkeypatch, sample):
    doc, chunks, vectors, _ = sample
    key = doc["document_id"]
    monkeypatch.setattr(loader, "SOURCE_PATH", tmp_path / "sources.csv")
    monkeypatch.setattr(loader, "CONFIG_PATH", tmp_path / "config.json")
    # Bypass the file loader's norm check to force a real database failure.
    vectors[1] = 0
    monkeypatch.setattr(loader, "load_index", lambda _: (vectors, chunks))
    with pytest.raises(psycopg.errors.CheckViolation) as error:
        loader.main()
    assert error.value.diag.constraint_name == "chk_embedding_norm"
    with loader.get_connection() as conn:
        for query in (
            "SELECT count(*) FROM app.documents WHERE document_id=%s",
            "SELECT count(*) FROM ai.document_chunks WHERE chunk_id LIKE %s || ':%%'",
            "SELECT count(*) FROM ai.document_embeddings WHERE model_name=%s",
        ):
            assert conn.execute(query, (key,)).fetchone() == (0,)
