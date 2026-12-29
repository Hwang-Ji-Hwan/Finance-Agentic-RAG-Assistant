import json
import time

from pathlib import Path

import numpy as np

from app.evaluation.analyze_tokens import load_chunk, analyze_token_lengths
from app.retrieval.embedding_model import MODEL_NAME, BATCH_SIZE, load_embedding_model, embed_documents

ROOT = Path(__file__).resolve().parents[3]

def validate_embeddings(embeddings: np.ndarray, expected_count: int, expected_dim: int) -> None:
    """임베딩 벡터의 형태와 정규화 상태를 검증한다."""

    # 기대하는 벡터 형태
    expected_shape = (expected_count, expected_dim)

    # Shape 검증
    if embeddings.shape != expected_shape:
        raise ValueError(
            f"임베딩 Shape 불일치: "
            f"expected={expected_shape}, actual={embeddings.shape}"
        )

    # 데이터 타입 검증
    if embeddings.dtype != np.float32:
        raise TypeError(f"잘못된 임베딩 dtype: {embeddings.dtype}")

    # NaN 및 Inf 검증
    if not np.isfinite(embeddings).all():
        raise ValueError("임베딩 벡터에 NaN 또는 Inf가 존재합니다.")

    # 각 임베딩 벡터의 L2 Norm 계산
    norms = np.linalg.norm(embeddings, axis=1)

    # L2 정규화 검증
    if not np.allclose(norms, 1.0, atol=1e-5, rtol=0):
        raise ValueError("임베딩 벡터가 정상적으로 정규화되지 않았습니다.")

def save_embeddings(embeddings: np.ndarray, chunks: list[dict], output_dir: Path, config: dict) -> None:
    """임베딩 벡터와 메타데이터 및 모델 설정을 저장한다."""

    # 벡터와 청크의 개수 검증
    if embeddings.shape[0] != len(chunks):
        raise ValueError("임베딩 벡터와 청크의 개수가 일치하지 않습니다.")

    # 출력 디렉터리 생성
    output_dir.mkdir(parents=True, exist_ok=True)

    # 출력 파일 경로
    embedding_path = output_dir / "embeddings.npy"
    metadata_path = output_dir / "metadata.jsonl"
    config_path = output_dir / "embedding_config.json"

    # 임베딩 벡터 저장
    np.save(embedding_path, embeddings, allow_pickle=False)

    # 메타데이터 저장
    with metadata_path.open("w", encoding="utf-8") as file:
        for index, item in enumerate(chunks):
            metadata = {
                **item,
                "embedding_index": index
            }

            json_line = json.dumps(metadata, ensure_ascii=False)

            file.write(json_line + "\n")

    # 임베딩 설정 저장
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=4)

def build_embeddings() -> None:
    """금융 문서 임베딩 생성 및 저장 파이프라인을 실행한다."""

    # 입력 및 출력 경로
    chunk_path = ROOT / "data" / "chunks" / "step7.jsonl"
    output_dir = ROOT / "data" / "embeddings"

    # 청크 데이터 로딩
    chunks = load_chunk(chunk_path)

    # 빈 데이터 검증
    if not chunks:
        raise ValueError("청크 데이터가 비어 있습니다.")

    print(f"전체 청크 수: {len(chunks)}")
    print(f"Embedding 모델: {MODEL_NAME}")

    # 모델 로딩
    model = load_embedding_model()
    embedding_dim = model.get_embedding_dimension()
    print(f"Device: {model.device}")
    print(f"Embedding Dimension: {embedding_dim}")

    # 토큰 입력 제한 검증
    token_stats = analyze_token_lengths(chunks=chunks, model=model)

    if token_stats["overflow_count"] > 0:
        raise ValueError("모델 입력 제한을 초과한 청크가 존재합니다.")

    # 처리 시간 측정 시작
    start_time = time.perf_counter()

    # Batch Embedding
    embeddings = embed_documents(chunks=chunks, model=model, batch_size=BATCH_SIZE)

    # 처리 시간 계산
    elapsed = time.perf_counter() - start_time

    # 임베딩 벡터 검증
    validate_embeddings(embeddings=embeddings, expected_count=len(chunks), expected_dim=embedding_dim)

    # 10. 모델 및 실험 설정
    config = {
        "model_name": MODEL_NAME,
        "embedding_dim": embedding_dim,
        "max_seq_length": model.max_seq_length,
        "batch_size": BATCH_SIZE,
        "normalized": True,
        "dtype": str(embeddings.dtype),
        "chunk_count": len(chunks),
        "device": str(model.device),
        "elapsed_seconds": elapsed,
    }

    # 벡터 및 메타데이터 저장
    save_embeddings(embeddings, chunks, output_dir, config)

    # 처리량 계산
    throughput = len(chunks) / elapsed

    print(f"Embedding Shape: {embeddings.shape}")
    print(f"Embedding dtype: {embeddings.dtype}")
    print(f"처리 시간: {elapsed:.2f}초")
    print(f"초당 처리 청크: {throughput:.2f}")
    print(f"저장 경로: {output_dir}")

if __name__ == "__main__":
    build_embeddings()