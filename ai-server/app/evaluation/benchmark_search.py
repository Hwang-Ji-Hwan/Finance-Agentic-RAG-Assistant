import time

from pathlib import Path
from collections.abc import Callable

import numpy as np
import psycopg

from sentence_transformers import SentenceTransformer

from app.database import get_connection

from app.evaluation.dataset_loader import load_ground_truth

from app.retrieval.embedding_model import load_embedding_model, embed_query

from app.retrieval.vector_search import load_index, search_by_vector as numpy_search_by_vector, search_top_k as numpy_search_top_k

from app.retrieval.pgvector_search import search_by_vector as pgvector_search_by_vector, search_top_k as pgvector_search_top_k

ROOT = Path(__file__).resolve().parents[3]

EMBEDDING_DIR = ROOT / "data" / "embeddings"

GROUND_TRUTH_PATH = ROOT / "evaluation" / "datasets" / "ground_truth.jsonl"

TOP_K_VALUES = (1, 3, 5)

WARMUP_ROUNDS = 2

REPEAT_ROUNDS = 40

def measure_latency(func: Callable, *args, **kwargs) -> tuple[object, float]:
    """함수를 실행하고 반환값과 소요시간(ms)을 반환한다."""

    start = time.perf_counter()

    result = func(*args, **kwargs)

    elapsed = (time.perf_counter() - start) * 1000

    return result, elapsed

def summarize_latency(latencies: list[float]) -> dict[str, float]:
    """지연 시간의 평균 및 백분위수를 계산한다."""

    values = np.asarray(latencies, dtype=np.float64)

    return {
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }

def benchmark_question(query: str, model: SentenceTransformer, embeddings: np.ndarray, metadata: list[dict], conn: psycopg.Connection, top_k: int) -> dict[str, float]:
    """하나의 질문에 대한 검색 구간별 지연 시간을 측정한다."""

    # 질문 임베딩 시간
    query_vector, embedding_ms = measure_latency(embed_query, query, model)

    # Numpy 순수 검색 시간
    _, numpy_search_ms = measure_latency(numpy_search_by_vector, query_vector, embeddings, metadata, top_k)

    # pgvector 검색 시간
    _, pgvector_search_ms = measure_latency(pgvector_search_by_vector, conn, query_vector, top_k=top_k)

    # Numpy 전체 검색 시간
    _, numpy_total_ms = measure_latency(numpy_search_top_k, query, model, embeddings, metadata, top_k)

    # pgvector 전체 검색시간
    _, pgvector_total_ms = measure_latency(pgvector_search_top_k, query, model, conn, top_k)

    return {
        "embedding": embedding_ms,
        "numpy_search": numpy_search_ms,
        "pgvector_search": pgvector_search_ms,
        "numpy_total": numpy_total_ms,
        "pgvector_total": pgvector_total_ms,
    }

def run_benchmark(questions: list[dict], model: SentenceTransformer, embeddings: np.ndarray, metadata: list[dict], conn: psycopg.Connection, top_k: int) -> dict:
    """Ground Truth 전체 질문의 검색 성능을 측정한다."""

    latencies = {
        "embedding": [],
        "numpy_search": [],
        "pgvector_search": [],
        "numpy_total": [],
        "pgvector_total": [],
    }

    print(f"Warm-up 시작: Top-{top_k}")

    # Warm-up
    for _ in range(WARMUP_ROUNDS):
        for question in questions:
            benchmark_question(question["question"], model, embeddings, metadata, conn, top_k)

    print(f"Benchmark 시작: Top-{top_k}")

    # 실제 성능 측정
    for _ in range(REPEAT_ROUNDS):
        for question in questions:
            result = benchmark_question(question["question"], model, embeddings, metadata, conn, top_k)

            for key, value in result.items():
                latencies[key].append(value)

    # 지표별 통계 계산
    summary = {key: summarize_latency(values) for key, values in latencies.items()}

    return {
        "top_k": top_k,
        "sample_count": len(latencies["embedding"]),
        "metrics": summary,
    }

def print_summary(summary: dict) -> None:
    """벤치마크 결과를 표 형태로 출력한다."""

    print()
    print("=" * 85)

    print(
        f"Top-{summary['top_k']} | "
        f"Samples: {summary['sample_count']}"
    )

    print("=" * 85)

    print(
        f"{'Metric':<22}"
        f"{'Mean':>12}"
        f"{'P50':>12}"
        f"{'P95':>12}"
        f"{'P99':>12}"
        f"{'Max':>12}"
    )

    print("-" * 85)

    for name, stats in summary["metrics"].items():

        print(
            f"{name:<22}"
            f"{stats['mean']:>12.4f}"
            f"{stats['p50']:>12.4f}"
            f"{stats['p95']:>12.4f}"
            f"{stats['p99']:>12.4f}"
            f"{stats['max']:>12.4f}"
        )

    print("=" * 85)
    print("Unit: ms")

def main() -> None:
    """NumPy와 pgvector 검색 성능을 비교한다."""

    print("임베딩 모델 로딩")

    model = load_embedding_model()

    print("문서 임베딩 로딩")

    embeddings, metadata = load_index(
        EMBEDDING_DIR
    )

    print("Ground Truth 로딩")

    questions = load_ground_truth(
        GROUND_TRUTH_PATH
    )

    print(f"Embedding Shape: {embeddings.shape}")
    print(f"Questions: {len(questions)}")
    print(f"Warm-up: {WARMUP_ROUNDS}")
    print(f"Repeat: {REPEAT_ROUNDS}")

    with get_connection() as conn:

        for top_k in TOP_K_VALUES:

            summary = run_benchmark(
                questions,
                model,
                embeddings,
                metadata,
                conn,
                top_k,
            )

            print_summary(summary)


if __name__ == "__main__":
    main()

