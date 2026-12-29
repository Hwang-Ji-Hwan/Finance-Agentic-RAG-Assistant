import json
import time

from pathlib import Path
from statistics import mean

from app.evaluation.dataset_loader import load_ground_truth

from app.retrieval.embedding_model import MODEL_NAME, load_embedding_model

from app.retrieval.vector_search import load_index, search_top_k


ROOT = Path(__file__).resolve().parents[3]

TOP_K = 5

def match_evidence(result: dict, evidence: dict) -> bool:
    """검색된 청크가 Ground Truth 근거와 일치하는지 검사한다."""

    # 문서 ID 비교
    if result["document_id"] != evidence["document_id"]:
        return False

    # 페이지 번호 비교
    if result["page_number"] != evidence["page_number"]:
        return False

    # 검색 결과 텍스트 정규화
    text = "".join(result["text"].split())

    # 정답 근거 텍스트 정규화
    target = "".join(evidence["text"].split())

    # 빈 근거 방지
    if not target:
        return False

    # 정답 근거 포함 여부 반환
    return target in text

def evaluate_question(question: dict, results: list[dict]) -> dict | None:
    """개별 질문의 Recall@K와 Reciprocal Rank를 계산한다."""

    # 정답 근거 목록
    evidence_list = question["evidence"]

    # 정답 근거가 없는 질문 제외
    if not evidence_list:
        return None

    # 중복 근거 집계 방지
    matched_evidence = set()

    # 최초 정답 검색 순위
    first_hit_rank = None

    # 검색 결과 순회
    for result in results:
        # 질문별 정답 근거 순회
        for index, evidence in enumerate(evidence_list):
            # 검색 결과와 정답 근거 비교
            if match_evidence(result, evidence):
                # 발견된 정답 근거 인덱스 저장
                matched_evidence.add(index)

                # 최초 정답 순위 기록
                if first_hit_rank is None:
                    first_hit_rank = result["rank"]

    # 근거 개수 계산
    evidence_count = len(evidence_list)
    hit_count = len(matched_evidence)

    # Recall 계산
    recall = hit_count / evidence_count

    # Reciprocal Rank 계산
    reciprocal_rank = (1 / first_hit_rank if first_hit_rank is not None else 0)

    # 평가 결과 반환
    return {
        "question_id": question["question_id"],
        "evidence_count": evidence_count,
        "hit_count": hit_count,
        "recall": recall,
        "first_hit_rank": first_hit_rank,
        "reciprocal_rank": reciprocal_rank,
    }

def evaluate_search(questions: list[dict], model, embeddings, metadata: list[dict], top_k: int = TOP_K) -> dict:
    """Ground Truth 기반 검색 성능을 평가한다."""

    # 질문별 평가 결과
    evaluations = []
    # 검색 지연 시간
    latencies = []

    # 전체 평가 질문 순회
    for question in questions:
        query = question["question"]

        # 검색 시간 측정 시작
        start_time = time.perf_counter()

        # Top-K 검색
        results = search_top_k(query, model, embeddings, metadata, top_k)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        latencies.append(elapsed_ms)

        # 질문 정보 출력
        print(f"\n[{question['question_id']}] {query}")

        # 검색 결과 출력
        for result in results:
            print(
                f"Rank {result['rank']} | "
                f"Score {result['score']:.4f} | "
                f"{result['document_id']} | "
                f"Page {result['page_number']}"
            )
            print(result["text"][:100])

        # 질문별 평가
        evaluation = evaluate_question(question, results)

        if evaluation is None:
            print("정답 근거 없음 - 검색 지표 집계 제외")
            continue

        # 검색 지연 시간 기록
        evaluation["latency_ms"] = elapsed_ms

        # 결과 누적
        evaluations.append(evaluation)

    # 전체 Recall 평균
    recall_at_k = mean(item["recall"] for item in evaluations) if evaluations else None

    # 전체 Reciprocal Rank 평균
    mrr_at_k = mean(item["reciprocal_rank"] for item in evaluations) if evaluations else None

    # 평균 검색 지연 시간
    mean_latency_ms = mean(latencies) if latencies else None

    return {
        "top_k": top_k,
        "total_questions": len(questions),
        "evaluated_questions": len(evaluations),
        "recall_at_k": recall_at_k,
        "mrr_at_k": mrr_at_k,
        "mean_latency_ms": mean_latency_ms,
        "details": evaluations,
    }

def main() -> None:
    """금융 문서 벡터 검색 및 Ground Truth 평가를 실행한다."""

    # 임베딩 데이터 경로
    embedding_dir = ROOT / "data" / "embeddings"

    # Ground Truth 경로
    ground_truth_path = ROOT / "evaluation" / "datasets" / "ground_truth.jsonl"

    # 모델 설정 파일 로딩
    config_path = embedding_dir / "embedding_config.json"

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    # 저장된 모델명 검증
    if config["model_name"] != MODEL_NAME:
        raise ValueError("문서 임베딩 모델과 질문 임베딩 모델이 다릅니다.")

    # 임베딩 모델 로딩
    model = load_embedding_model()

    # 저장된 벡터와 메타데이터 로딩
    embeddings, metadata = load_index(embedding_dir)

    # 모델 출력 차원 확인
    if embeddings.shape[1] != model.get_embedding_dimension():
        raise ValueError("Embedding Dimension 불일치")

    # Ground Truth 로딩
    questions = load_ground_truth(ground_truth_path)

    print(f"Embedding Shape: {embeddings.shape}")
    print(f"전체 질문 수: {len(questions)}")
    print(f"Top-K: {TOP_K}")

    evaluation = evaluate_search(questions, model, embeddings, metadata, top_k=TOP_K)

    print(json.dumps(evaluation, ensure_ascii=False, indent=4))

if __name__ == "__main__":
    main()






