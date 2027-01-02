import json

from pathlib import Path

import numpy as np

from sentence_transformers import SentenceTransformer

from app.retrieval.embedding_model import embed_query

def load_index(embedding_dir: Path) -> tuple[np.ndarray, list[dict]]:
    """저장된 문서 임베딩과 메타데이터를 불러온다."""

    # 임베딩 및 메타데이터 경로
    embedding_path = embedding_dir / "embeddings.npy"
    metadata_path = embedding_dir / "metadata.jsonl"

    # 임베딩 벡터 로딩
    embeddings = np.load(embedding_path, allow_pickle=False)

    # 메타데이터 로딩
    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = [json.loads(line) for line in file]

    # 빈 데이터 및 배열 차원 검증
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("옳바른 임베딩 행렬이 아닙니다.")

    # 벡터와 메타데이터 개수 검증
    if embeddings.shape[0] != len(metadata):
        raise ValueError("벡터와 메타데이터 개수가 일치하지 않습니다.")

    # 메타데이터 인덱스 검증
    for index, item in enumerate(metadata):
        if item["embedding_index"] != index:
            raise ValueError( f"메타데이터 인덱스 불일치: {item["embedding_index"]}")

    # 문서 벡터 정규화 검사
    norms = np.linalg.norm(embeddings, axis=1)

    # L2 정규화 검증
    if not np.allclose(norms, 1.0, atol=1e-5, rtol=0):
        raise ValueError("임베딩 벡터가 정상적으로 정규화되지 않았습니다.")

    return embeddings, metadata

def cosine_similarity(query_vector: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """정규화된 질문 벡터와 문서 벡터의 코사인 유사도를 계산한다."""

    # 질문 벡터 차원 검증
    if query_vector.ndim != 1:
        raise ValueError("질문 벡터는 1차원이어야 합니다.")

    # 문서 벡터 차원 검증
    if embeddings.ndim != 2:
        raise ValueError("문서 벡터는 2차원이어야 합니다.")

    # Embedding Dimension 일치 검증
    if query_vector.shape[0] != embeddings.shape[1]:
        raise ValueError("질문과 문서의 임베딩 차원이 다릅니다.")

    # 질문 벡터 정규화 검사
    query_norm = np.linalg.norm(query_vector)

    # L2 정규화 검증
    if not np.isclose(query_norm, 1.0, atol=1e-5, rtol=0):
        raise ValueError("질문 벡터가 정상적으로 정규화되지 않았습니다.")

    # 전체 문서 코사인 유사도 계산
    scores = embeddings @ query_vector

    # 부동소수점 오차 처리
    return np.clip(scores, -1.0, 1.0)

def search_top_k(query: str, model: SentenceTransformer, embeddings: np.ndarray, metadata: list[dict], top_k: int = 5) -> list[dict]:
    """사용자 질문을 임베딩하고 Numpy 검색을 수행한다."""

    query_vector = embed_query(query, model)

    return search_by_vector(query_vector, embeddings, metadata, top_k)

def search_by_vector(query_vector: np.ndarray, embeddings: np.ndarray, metadata: list[dict], top_k: int = 5) -> list[dict]:
    """질문 벡터를 이용해 Numpy Top-k 검색을 수행한다."""

    if top_k <= 0:
        raise ValueError("top_k는 양수여야 합니다.")

    if len(metadata) != embeddings.shape[0]:
        raise ValueError("벡터와 메타데이터 개수가 일치하지 않습니다.")

    scores = cosine_similarity(query_vector, embeddings)

    k = min(top_k, len(scores))

    top_indices = np.argsort(-scores, kind="stable")[:k]

    results = []

    for rank, index in enumerate(top_indices, start=1):
        result = {
            **metadata[int(index)],
            "rank" : rank,
            "score" : float(scores[index])
        }

        results.append(result)

    return results