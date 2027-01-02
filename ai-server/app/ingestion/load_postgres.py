import csv
import json

from datetime import date, datetime, time
from pathlib import Path
from uuid import UUID
from zoneinfo import ZoneInfo

import numpy as np
import psycopg

from app.database import get_connection
from app.retrieval.vector_search import load_index

ROOT = Path(__file__).resolve().parents[3]

SOURCE_PATH = ROOT / "data" / "sources.csv"
EMBEDDING_DIR = ROOT / "data" / "embeddings"
CONFIG_PATH = EMBEDDING_DIR / "embedding_config.json"
MODEL_VERSION = "step8-v1"

def load_documents(path: Path) -> list[dict]:
    """금융 문서 메타데이터를 CSV에서 불러온다."""

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        documents = list(reader)

    if not documents:
        raise ValueError("문서 데이터가 비어 있습니다.")

    document_ids = [doc["document_id"] for doc in documents]

    # 문서 ID 중복 검증
    if len(document_ids) != len(set(document_ids)):
        raise ValueError("문서 ID가 중복되었습니다.")

    for doc in documents:
        if not doc["document_id"].strip():
            raise ValueError("문서 ID가 비어 있습니다.")

        if not doc["title"].strip():
            raise ValueError("문서 제목이 비어 있습니다.")

        if int(doc["page_count"]) <= 0:
            raise ValueError("페이지 수가 올바르지 않습니다.")

    return documents

def parse_published_date(value: str) -> date | None:
    """발행 연월은 해당 월의 1일로 변환한다."""

    value = value.strip()

    if not value:
        return None

    if len(value) == 7:
        value = f"{value}-01"

    return date.fromisoformat(value)

def parse_downloaded_at(value: str) -> datetime | None:
    """다운로드 날짜를 한국 시간 자정으로 변환한다."""

    value = value.strip()

    if not value:
        return None

    downloaded_date = date.fromisoformat(value)

    return datetime.combine(downloaded_date, time.min, tzinfo=ZoneInfo("Asia/Seoul"))

def load_embedding_config(path: Path) -> dict:
    """임베딩 설정을 불러온다."""

    with path.open("r", encoding="utf-8") as file:
        config = json.load(file)

        if config["embedding_dim"] != 384:
            raise ValueError("임베딩 차원이 올바르지 않습니다.")

        if config["normalized"] is not True:
            raise ValueError("정규화되지 않은 임베딩입니다.")

        if config["dtype"] != "float32":
            raise ValueError("벡터 데이터 타입 오류")

        if not config["model_name"].strip():
            raise ValueError("임베딩 모델 이름이 없습니다.")

    return config

def upsert_documents(
    cur: psycopg.Cursor,
    documents: list[dict]
) -> dict[str, UUID]:
    """문서를 저장하고 document_id와 UUID 매핑을 반환한다."""

    sql = """
        INSERT INTO app.documents (
            document_id,
            title,
            publisher,
            published_date,
            source_url,
            file_name,
            page_count,
            license,
            downloaded_at,
            file_hash
        )
        VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s
        )
        ON CONFLICT (document_id)
        DO UPDATE SET
            title = EXCLUDED.title,
            publisher = EXCLUDED.publisher,
            published_date = EXCLUDED.published_date,
            source_url = EXCLUDED.source_url,
            file_name = EXCLUDED.file_name,
            page_count = EXCLUDED.page_count,
            license = EXCLUDED.license,
            downloaded_at = EXCLUDED.downloaded_at,
            file_hash = EXCLUDED.file_hash
        RETURNING id
    """

    document_map: dict[str, UUID] = {}

    for doc in documents:

        cur.execute(
            sql,
            (
                doc["document_id"],
                doc["title"],
                doc["publisher"],
                parse_published_date(doc["published_date"]),
                doc["source_url"],
                doc["file_name"],
                int(doc["page_count"]),
                doc["license"],
                parse_downloaded_at(doc["downloaded_at"]),
                doc["file_hash"],
            )
        )

        row = cur.fetchone()

        if row is None:
            raise RuntimeError("문서 UUID 조회 실패")

        document_map[doc["document_id"]] = row[0]

    return document_map

def upsert_chunks(cur: psycopg.Cursor, metadata: list[dict], document_map: dict[str, UUID]) -> dict[str, UUID]:
    """청크를 일괄 저장하고 chunk_id와 UUID를 연결한다."""

    sql = """
        INSERT INTO ai.document_chunks (
            document_uuid,
            chunk_id,
            page_number,
            start_offset,
            end_offset,
            content
        )
        VALUES (%s, %s, %s, %s, %s, %s)

        ON CONFLICT (chunk_id)
        DO UPDATE SET
            document_uuid = EXCLUDED.document_uuid,
            page_number = EXCLUDED.page_number,
            start_offset = EXCLUDED.start_offset,
            end_offset = EXCLUDED.end_offset,
            content = EXCLUDED.content
    """

    rows = []

    for chunk in metadata:
        document_uuid = document_map[chunk["document_id"]]

        row = (
            document_uuid,
            chunk["chunk_id"],
            chunk["page_number"],
            chunk["start"],
            chunk["end"],
            chunk["text"]
        )

        rows.append(row)

    cur.executemany(sql, rows)

    # 이번에 처리한 청크 UUID조회
    chunk_ids = [chunk["chunk_id"] for chunk in metadata]

    cur.execute(
        """
        SELECT chunk_id, id
        FROM ai.document_chunks
        WHERE chunk_id = ANY(%s)
        """,
        (chunk_ids,)
    )

    chunk_map = dict(cur.fetchall())

    if len(chunk_map) != len(metadata):
        raise RuntimeError("청크 UUID 매핑 실패")

    return chunk_map

def upsert_embeddings(cur: psycopg.Cursor, metadata: list[dict], embeddings: np.ndarray, chunk_map: dict[str, UUID], model_name: str, model_version: str) -> None:
    """청크별 임베딩 벡터를 일괄 저장한다."""

    sql = """
        INSERT INTO ai.document_embeddings (
            chunk_uuid,
            model_name,
            model_version,
            embedding_index,
            embedding
        )
        VALUES (%s, %s, %s, %s, %s)

        ON CONFLICT (
            chunk_uuid,
            model_name,
            model_version
        )
        DO UPDATE SET
            embedding_index = EXCLUDED.embedding_index,
            embedding = EXCLUDED.embedding
    """

    rows = []

    for chunk in metadata:

        chunk_uuid = chunk_map[chunk["chunk_id"]]

        index = chunk["embedding_index"]

        vector = embeddings[index]

        row = (
            chunk_uuid,
            model_name,
            model_version,
            index,
            vector
        )

        rows.append(row)

    cur.executemany(sql, rows)

def main() -> None:
    """금융 문서와 임베딩을 PostgreSQL에 적재한다."""

    print("금융 문서 로딩")
    documents = load_documents(SOURCE_PATH)

    print("임베딩 및 메타데이터 로딩")
    embeddings, metadata = load_index(EMBEDDING_DIR)

    config = load_embedding_config(CONFIG_PATH)

    print("데이터 무결성 검증")

    model_name = config["model_name"]

    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(metadata)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Model: {model_name}")

    with get_connection() as conn:
        with conn.cursor() as cur:

            print("문서 및 청크 적재")
            document_map = upsert_documents(cur, documents)
            chunk_map = upsert_chunks(cur, metadata, document_map)

            print("임베딩 벡터 적재")
            upsert_embeddings(cur, metadata, embeddings, chunk_map, model_name, MODEL_VERSION)

    print("PostgreSQL 적재 및 커밋 완료")

if __name__ == "__main__":
    main()



