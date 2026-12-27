import json

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from app.ingestion.chunker import chunk_page
from app.evaluation.dataset_loader import load_ground_truth

# 프로젝트 루트 디렉터리
ROOT = Path(__file__).resolve().parents[3]

def build_chunks(paths: list[Path]) -> tuple[list[dict], int]:
    """여러 JSONL 문서를 청킹하고 전체 청크와 원문 글자 수를 반환한다."""

    # 전체 청크 저장
    chunks = []
    # 원문 전체 글자 수
    original_chars = 0

    for path in paths:
        with path.open("r", encoding="utf-8") as file:
            # 페이지 별 순회
            for line in file:
                page = json.loads(line)

                # 페이지 원문 추출
                text = page["text"]

                # 빈 페이지 제외
                if not text.strip():
                    continue

                original_chars += len(text)

                # 페이지 단위 청킹
                page_chunks = chunk_page(page)

                # 전체 청크 리스트에 추가
                chunks.extend(page_chunks)

    return chunks, original_chars


def save_chunks(chunks: list[dict], output: Path) -> None:
    """생성한 청크를 JSONL 파일로 저장한다."""

    # 출력 디렉터리 생성
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as file:
        # 청크 별 저장
        for chunk in chunks:
            json_line = json.dumps(chunk, ensure_ascii=False)

            # 한 줄씩 저장
            file.write(json_line + "\n")



def summarize(chunks: list[dict], original_chars: int, short_limit: int = 100) -> dict:
    """청킹 결과의 길이 분포와 중복 문자 비율을 분석한다."""

    # 청크가 존재하지 않는 경우
    if not chunks:
        return {
            "count": 0,
            "by_document": {},
            "pages": 0,
            "mean_length": 0,
            "median_length": 0,
            "min_length": 0,
            "max_length": 0,
            "short_pct": 0,
            "overlap_pct": 0,
        }

    # 각 청크의 텍스트 길이 계산
    lengths = [len(chunk["text"]) for chunk in chunks]

    # 전체 청크 개수
    count = len(chunks)

    # 문서별 청크 개수 집계
    by_document = dict(Counter(chunk["document_id"] for chunk in chunks))

     # 문서 ID와 페이지 번호 조합으로 중복 제거
    unique_pages = {
    (chunk["document_id"], chunk["page_number"]) for chunk in chunks
    }

    # 전체 처리 페이지 개수
    pages = len(unique_pages)

    # 청크 길이 통계
    mean_length = mean(lengths)
    median_length = median(lengths)
    min_length = min(lengths)
    max_length = max(lengths)

    # 짧은 청크 개수
    short_count = sum(1 for length in lengths if length < short_limit)

    # 짧은 청크 비율
    short_pct = (short_count / count) * 100

    # 청킹 이후 전체 글자 수
    total_chars = sum(lengths)

    # 중복된 글자 수
    overlap_chars = total_chars - original_chars

    # 중복 문자 비율
    overlap_pct = (overlap_chars / original_chars) * 100

    return {
        "count": count,
        "by_document": by_document,
        "pages": pages,
        "mean_length": mean_length,
        "median_length": median_length,
        "min_length": min_length,
        "max_length": max_length,
        "short_pct": short_pct,
        "overlap_pct": overlap_pct,
    }


def evidence_coverage(chunks: list[dict], questions: list[dict]) -> tuple[int, int]:
    """Ground Truth 근거가 개별 청크에 온전히 포함되는지 검증"""

    # 페이지별 청크 그룹화
    by_page = defaultdict(list)

    # 전체 청크 순회
    for chunk in chunks:
        # 문서 ID와 페이지 번호를 조합한 Key
        key = (chunk["document_id"], chunk["page_number"])

        # 청크 텍스트 공백 정규화
        normalized_text = "".join(chunk["text"].split())

        # 페이지별 청크 저장
        by_page[key].append(normalized_text)

    # 청크에 온전히 포함된 근거 수
    hits = 0
    # 전체 정답 근거 수
    total = 0

    # Ground Truth 질문 순회
    for question in questions:
        # 질문별 정답 근거 순회
        for evidence in question["evidence"]:
            # 전체 근거 수 증가
            total += 1

            # 정답 근거의 문서 및 페이지 정보
            key = (evidence["document_id"], evidence["page_number"])

            # 정답 근거 텍스트 정규화
            target = "".join(evidence["text"].split())

            # 해당 페이지의 청크 중 근거 전체가 포함된 청크가 있는지 검사
            if any(target in text for text in by_page[key]):
                hits += 1

    return (hits, total)

def analyze() -> None:
    """금융 문서 청킹 및 품질 평가 파이프라인을 실행한다."""

    # 입력 문서 경로
    paths = [
        ROOT / "data" / "processed" / "DOC001.jsonl",
        ROOT / "data" / "processed" / "DOC002.jsonl"
    ]

    # Ground Truth 경로
    ground_truth_path = (ROOT / "evaluation" / "datasets" / "ground_truth.jsonl")

    # 청크 저장 경로
    output = ROOT / "data" / "chunks" / "step7.jsonl"

    # Ground Truth 데이터 로딩
    questions = load_ground_truth(ground_truth_path)

    # 전체 문서 청킹
    chunks, original_chars = build_chunks(paths)

    # 청킹 통계 분석
    stats = summarize(chunks, original_chars)

    # Ground Truth 근거 보존 여부 평가
    hits, total = evidence_coverage(chunks, questions)

    # Evidence Coverage 계산 및 출력
    if total > 0:
        coverage = (hits / total) * 100

        print(
            f"Evidence Coverage: "
            f"{hits}/{total} "
            f"({coverage:.2f}%)"
        )
    else:
        print("평가할 정답 근거가 없습니다.")

    # 청킹 결과 출력
    print(f"전체 청크 수: {len(chunks)}")
    print(f"원문 전체 글자 수: {original_chars}")

    # 통계 결과 출력
    print(json.dumps(stats, ensure_ascii=False, indent=4))

    # 전체 청크 저장
    save_chunks(chunks, output)
    print(f"청크 저장 완료: {output}")


if __name__ == "__main__":
    analyze()


