"""Run with RUN_POSTGRES_TESTS=1 against the local Compose PostgreSQL service."""

import os
from pathlib import Path
import subprocess
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    os.getenv("RUN_POSTGRES_TESTS") != "1",
    reason="requires local Compose PostgreSQL and pgvector",
)


def psql(sql):
    result = subprocess.run(
        ["docker", "compose", "exec", "-T", "postgres", "sh", "-c",
         'psql -XqAt -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'],
        input=sql, cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_schema_file_fresh_install():
    # Keep DDL isolated from existing tables, including when the script is rerun.
    import re

    ddl = (ROOT / "infra/postgres/02-schema.sql").read_text(encoding="utf-8")
    suffix = uuid4().hex
    ddl = re.sub(r"\b(app|ai)\b", rf"\g<1>_{suffix}", ddl)
    ddl, count = re.subn(r"(?im)^\s*COMMIT;\s*$", "ROLLBACK;", ddl)
    assert count == 1
    psql(ddl)


def test_live_indexes():
    assert psql("""
        SELECT count(*) FROM pg_indexes WHERE schemaname='ai' AND
        ((indexname='idx_chunks_document_page' AND tablename='document_chunks'
          AND indexdef LIKE '%(document_uuid, page_number)')
        OR (indexname='idx_embeddings_model' AND tablename='document_embeddings'
          AND indexdef LIKE '%(model_name, model_version)'));
    """) == "2"


# Seed valid nonzero positions so independent checks still run if zero is rejected.
SEED = r"""
BEGIN;
SET LOCAL lock_timeout = '3s';
INSERT INTO app.documents(document_id,title,source_url,file_name,page_count)
VALUES ('{key}','테스트','https://example.org','test.pdf',1)
RETURNING id AS doc \gset
INSERT INTO ai.document_chunks(document_uuid,chunk_id,page_number,start_offset,end_offset,content)
VALUES (:'doc','{key}',1,1,3,'금리') RETURNING id AS chunk \gset
INSERT INTO ai.document_embeddings(chunk_uuid,model_name,model_version,embedding_index,embedding)
VALUES (:'chunk','test','v1',1,array_prepend(1::real,array_fill(0::real,ARRAY[383]))::vector);
"""

DOC = "UPDATE app.documents SET {} WHERE id=:'doc';"
CHUNK = "UPDATE ai.document_chunks SET {} WHERE id=:'chunk';"
VECTOR = "UPDATE ai.document_embeddings SET {} WHERE chunk_uuid=:'chunk';"
COPY_VECTOR = """
INSERT INTO ai.document_embeddings(chunk_uuid,model_name,model_version,embedding_index,embedding)
SELECT chunk_uuid,model_name,{},embedding_index,embedding
FROM ai.document_embeddings WHERE chunk_uuid=:'chunk';
"""


@pytest.mark.parametrize("statement", [
    pytest.param(CHUNK.format("start_offset=0,end_offset=2"), id="first-offset"),
    pytest.param(VECTOR.format("embedding_index=0"), id="first-index"),
    pytest.param(COPY_VECTOR.format("'v2'"), id="second-model-version"),
    pytest.param(VECTOR.format("embedding=embedding * array_fill(1.000005::real,ARRAY[384])::vector"),
                 id="within-tolerance"),
])
def test_valid_rows(statement):
    psql(SEED.format(key=uuid4().hex) + statement + "\nROLLBACK;")


@pytest.mark.parametrize("statement,code", [
    (DOC.format("page_count=0"), "23514"),
    (DOC.format("title=NULL"), "23502"),
    (CHUNK.format("page_number=0"), "23514"),
    (CHUNK.format("start_offset=-1,end_offset=1"), "23514"),
    (CHUNK.format("end_offset=1"), "23514"),
    (CHUNK.format("content='  '"), "23514"),
    (CHUNK.format("content='금'"), "23514"),
    (CHUNK.format("document_uuid=gen_random_uuid()"), "23503"),
    (VECTOR.format("chunk_uuid=gen_random_uuid()"), "23503"),
    (VECTOR.format("embedding_index=-1"), "23514"),
    (VECTOR.format("embedding=NULL"), "23502"),
    (VECTOR.format("embedding='[1,0,0]'"), "22000"),
    (VECTOR.format("embedding=array_fill(0::real,ARRAY[384])::vector"), "23514"),
    pytest.param(VECTOR.format("embedding=embedding * array_fill(1.00005::real,ARRAY[384])::vector"),
                 "23514", id="outside-tolerance"),
    (COPY_VECTOR.format("model_version"), "23505"),
    ("""INSERT INTO app.documents(document_id,title,source_url,file_name,page_count)
        SELECT document_id,title,source_url,file_name,page_count FROM app.documents
        WHERE id=:'doc';""", "23505"),
    ("""INSERT INTO ai.document_chunks(document_uuid,chunk_id,page_number,start_offset,end_offset,content)
        SELECT document_uuid,chunk_id,page_number,start_offset,end_offset,content
        FROM ai.document_chunks WHERE id=:'chunk';""", "23505"),
])
def test_rejected_rows(statement, code):
    # Capture only the tested statement's SQLSTATE. Roll back even on unexpected success.
    sql = SEED.format(key=uuid4().hex) + "\n\\set ON_ERROR_STOP off\n" + statement
    actual = psql(sql + "\n\\echo :SQLSTATE\nROLLBACK;")
    assert actual == code, statement


def test_cascade_and_rollback():
    key = uuid4().hex
    result = psql(SEED.format(key=key) + f"""
        DELETE FROM app.documents WHERE id=:'doc';
        SELECT count(*) FROM ai.document_chunks WHERE id=:'chunk';
        SELECT count(*) FROM ai.document_embeddings WHERE chunk_uuid=:'chunk';
        ROLLBACK;
        SELECT count(*) FROM app.documents WHERE document_id='{key}';
    """)
    assert result.splitlines() == ["0", "0", "0"]
