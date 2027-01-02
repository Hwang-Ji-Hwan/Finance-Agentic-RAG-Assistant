import numpy as np
import psycopg

from psycopg.rows import dict_row
from sentence_transformers import SentenceTransformer

from app.database import get_connection

from app.retrieval.embedding_model import load_embedding_model, embed_query, MODEL_NAME

from app.ingestion.load_postgres import MODEL_VERSION

def search_by_vector(conn:psycopg.Connection, query_vector: np.ndarray, top_k: int = 5, model_name: str = MODEL_NAME, model_version: str = MODEL_VERSION) -> list[dict]:
    """질문 벡터와 가장 유사한 상위 K개 청크를 검색한다."""

    if top_k <= 0:
        raise ValueError("top_k는 양수여야 합니다.")

    sql = """
        SELECT
            d.document_id,
            d.title,
            d.source_url,

            c.chunk_id,
            c.page_number,
            c.start_offset AS "start",
            c.end_offset AS "end",
            c.content AS "text",

            e.embedding_index,

            1 - (
                e.embedding <=> %(query_vector)s
            ) AS score

        FROM ai.document_embeddings AS e

        JOIN ai.document_chunks AS c
            ON e.chunk_uuid = c.id

        JOIN app.documents AS d
            ON c.document_uuid = d.id

        WHERE e.model_name = %(model_name)s
          AND e.model_version = %(model_version)s

        ORDER BY
            e.embedding <=> %(query_vector)s ASC,
            e.embedding_index ASC

        LIMIT %(top_k)s
    """

    params = {
        "query_vector" : query_vector,
        "model_name" : model_name,
        "model_version" : model_version,
        "top_k" : top_k
    }

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        results = cur.fetchall()

    for rank, result in enumerate(results, start=1):
        result["rank"] = rank
        result["score"] = float(result["score"])

    return results

def search_top_k(query: str, model: SentenceTransformer, conn: psycopg.Connection, top_k: int = 5) -> list[dict]:
    """사용자 질문을 임베딩하고 pgvector 검색을 수행한다."""

    # 질문 임베딩
    query_vector = embed_query(query, model)

    # PostgreSQL 벡터 검색
    return search_by_vector(conn, query_vector, top_k)

def main() -> None:
    """실제 금융 질문으로 pgvector 검색을 실행한다."""

    query = (
        "은행에서 개인의 신용도에 따라 기본 금리에 "
        "추가로 붙이는 금리를 무엇이라고 하나요?"
    )

    print("임베딩 모델 로딩")

    model = load_embedding_model()

    print("PostgreSQL 연결")

    with get_connection() as conn:
        results = search_top_k(query, model, conn)

    print(f"\\nQuestion: {query}")

    for result in results:
        print("-" * 70)

        print(
            f"Rank {result['rank']} | "
            f"Score {result['score']:.6f}"
        )

        print(f"Document: {result['title']}")

        print(f"Document ID: {result['document_id']}")

        print(f"Page: {result['page_number']}")

        print(f"Chunk ID: {result['chunk_id']}")

        print(f"Content: {result['text'][:200]}")

if __name__ == "__main__":
    main()
