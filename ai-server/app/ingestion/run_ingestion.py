import pymupdf
from pathlib import Path

from app.ingestion.source_loader import load_sources
from app.ingestion.file_validator import validate_file
from app.ingestion.pdf_parser import extract_pdf
from app.ingestion.jsonl_writer import save_jsonl

def process_document(
        source: dict,
        raw_dir: Path,
        processed_dir: Path,
) -> int:
    """금융 문서 한 건을 검증하고 파싱하여 저장한다."""

    # PDF 파일 경로 생성
    file_path = raw_dir / source["file_name"]

    # 파일 무결성 검증
    is_valid = validate_file(file_path, expected_hash=source["file_hash"])

    if not is_valid:
        raise ValueError(f"파일 무결성 검증 실패: {file_path}")

    # PDF 파일 파싱
    pages = extract_pdf(file_path, source["document_id"], source["source_url"])

    # JSONL 출력 경로 생성
    output_path = processed_dir / f"{source['document_id']}.jsonl"

    # JSONL 저장
    saved_count = save_jsonl(pages, output_path)

    # 저장 결과 검증
    if saved_count != source["page_count"]:
        raise ValueError(
            f"저장된 페이지 수({saved_count})가 원본 페이지 수({source['page_count']})와 다릅니다."
        )
    
    return saved_count

def main() -> None:
    """전체 금융 문서 데이터 처리 파이프라인을 실행함."""

    project_root = Path(__file__).resolve().parents[3]

    csv_path = project_root / "data" / "sources.csv"
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"

    sources = load_sources(csv_path)

    # 처리 결과 통계
    success_count = 0
    failure_count = 0
    total_page_count = 0

    print("=" * 50)
    print("금융 문서 데이터 처리 시작")
    print("=" * 50)

    for source in sources:

        document_id = source["document_id"]

        try:
            saved_count = process_document(source, raw_dir, processed_dir)
            success_count += 1
            total_page_count += saved_count
            print(f"[성공] 문서 ID: {document_id}, 저장된 페이지 수: {saved_count}")
        
        except (OSError, ValueError, pymupdf.FileDataError) as e:
            failure_count += 1
            print(f"[실패] 문서 ID: {document_id}, 오류: {e}")
    
    print("=" * 50)
    print(f"전체 문서: {len(sources)}개")
    print(f"성공 문서: {success_count}개")
    print(f"실패 문서: {failure_count}개")
    print(f"전체 저장 페이지: {total_page_count}개")
    print("=" * 50)

if __name__ == "__main__":
    main()