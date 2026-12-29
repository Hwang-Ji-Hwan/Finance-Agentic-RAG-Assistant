import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# Embedding 모델 설정
MODEL_NAME = "intfloat/multilingual-e5-small"

# E5 입력 prefix
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

BATCH_SIZE = 32

def get_device() -> str:
    """사용 가능한 연산 디바이스를 선택한다."""

    # NVIDIA GPU
    if torch.cuda.is_available():
        return "cuda"

    # Apple Silicon GPU
    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"

def load_embedding_model(model_name:str = MODEL_NAME) -> SentenceTransformer:
    """Embedding 모델을 로딩"""

    # 실행 디바이스 선택
    device = get_device()

    # 모델 로딩
    model = SentenceTransformer(model_name, device=device)

    return model

def prepare_passage(text: str) -> str:
    """E5 문서 임베딩을 위한 입력 문자열 생성"""

    return f"{PASSAGE_PREFIX}{text}"

def prepare_query(text:str) -> str:
    """E5 질문 임베딩을위한 입력 문자열을 생성한다."""

    return f"{QUERY_PREFIX}{text}"

def embed_documents(chunks: list[dict], model: SentenceTransformer, batch_size:int = BATCH_SIZE) -> np.ndarray:
    """금융 문서 청크를 임베딩 벡터로 변환한다."""

    # 빈 청크 데이터 검증
    if not chunks:
        raise ValueError("임베딩할 청크가 없습니다.")

    # Batch Size 검증
    if batch_size <= 0:
        raise ValueError("Batch Size는 양수이어야 합니다.")

    # E5 문서 입력 전처리
    texts = [ prepare_passage(chunk["text"]) for chunk in chunks]

    # Batch Embedding 생성
    embedding = model.encode(
        texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True
    )

    return embedding.astype(np.float32, copy=False)

def embed_query(query: str, model: SentenceTransformer) -> np.ndarray:
    """사용자 질문을 임베딩 벡터로 변환한다."""

    # 빈 질문 검증
    if not query.strip():
        raise ValueError("질문이 비어 있습니다.")

    # E5 질문 전처리
    text = prepare_query(query)

    # 질문 임베딩
    embedding = model.encode(
        text,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # float32 변환 및 반환
    return embedding.astype(np.float32, copy=False)