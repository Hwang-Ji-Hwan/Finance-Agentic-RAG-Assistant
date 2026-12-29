import json

from pathlib import Path
from statistics import mean, median

from sentence_transformers import SentenceTransformer

from app.retrieval.embedding_model import MODEL_NAME, load_embedding_model, prepare_passage

ROOT = Path(__file__).resolve().parents[3]

def load_chunk(path: Path) -> list[dict]:
    """저장된 청크 JSONL 파일을 불러온다."""

    chunks = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            chunk = json.loads(line)
            chunks.append(chunk)

    return chunks

def analyze_token_lengths(chunks: list[dict], model: SentenceTransformer) -> dict:
    # Tokenizer 가져오기
    tokenizer = model.tokenizer

    # 최대 입력 토큰 길이
    max_seq_length = model.max_seq_length

    # 전체 토큰 길이 저장
    token_lengths = []

    # 입력 제한 초과 청크 ID 저장
    overflow_ids = []

    for chunk in chunks:
        # E5 문서 입력 전처리
        text = prepare_passage(chunk["text"])

        # Tokenization
        token_ids = tokenizer.encode(text, add_special_tokens=True, truncation=False)

        # 토큰 길이 계산
        token_count = len(token_ids)

        # 토큰 길이 저장
        token_lengths.append(token_count)

        # 입력 제한 초과 여부 검사
        if token_count > max_seq_length:
            overflow_ids.append(chunk["chunk_id"])

    # 전체 청크 수
    count = len(chunks)

    # 입력 제한 초과 청크 수
    overflow_count = len(overflow_ids)

    # 입력 제한 초과 비율
    overflow_pct = ((overflow_count/count) * 100 if count > 0 else 0)

    return {
        "count": count,
        "max_seq_length": max_seq_length,
        "mean_tokens": mean(token_lengths) if count > 0 else 0,
        "median_tokens": median(token_lengths) if count > 0 else 0,
        "min_tokens": min(token_lengths, default=0),
        "max_tokens": max(token_lengths, default=0),
        "overflow_count": overflow_count,
        "overflow_pct": overflow_pct,
        "overflow_ids": overflow_ids,
    }

def analyze() -> None:
    """Embedding 모델을 로딩하고 전체 청크의 토큰 길이를 분석"""

    # 청크 데이터 경로
    chunk_path = (ROOT / "data" / "chunks" / "step7.jsonl")

    # 청크 로딩
    chunks = load_chunk(chunk_path)
    print(f"전체 청크 수: {len(chunks)}")
    print(f"Embedding 모델: {MODEL_NAME}")

    # 모델 로딩
    model = load_embedding_model(MODEL_NAME)

    # 모델 정보 확인
    print(f"Device: {model.device}")
    print(f"최대 입력 토큰: {model.max_seq_length}")

    # 토큰 길이 분석
    stats = analyze_token_lengths(chunks, model)

    # 분석 결과 출력
    print(json.dumps(stats, ensure_ascii=False, indent=4))

if __name__ == "__main__":
    analyze()