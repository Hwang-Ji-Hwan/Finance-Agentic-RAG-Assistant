import pymupdf
from pathlib import Path

from app.ingestion.source_loader import load_sources
from app.ingestion.file_validator import validate_file
from app.ingestion.pdf_parser import extract_pdf
from app.ingestion.jsonl_writer import save_jsonl

import tempfile
from contextlib import closing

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

    # JSONL 출력 경로 생성
    output_path = processed_dir / f"{source['document_id']}.jsonl"

    # 임시 파일을 생성하기 전 전체 출력 디렉토리를 준비
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 임시 파일 경로 초기화
    # 파일 생성 자체가 실패하는 상황을 고려
    temp_path = None

    try:
        # 임시 파일 생성
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent, delete=False, suffix=".temp", prefix=source["document_id"] + "_"
        ) as temp_file:
            
            # 생성된 임시 파일의 name을 가져와서 Path 객체로 변환 후, temp_path에 저장
            temp_path = Path(temp_file.name)

        # PDF Generator 관리
        with closing(extract_pdf(file_path, source["document_id"], source["source_url"])) as pages:

            # JSONL 저장
            saved_count = save_jsonl(pages, temp_path)

            # 저장 결과 검증
            if saved_count != source["page_count"]:
                raise ValueError(
                    f"저장된 페이지 수({saved_count})가 원본 페이지 수({source['page_count']})와 다릅니다."
                )
        
        temp_path.replace(output_path)
                
        return saved_count

    finally:

        # 임시 파일 경로가 생성된 경우에만 정리함
        # 정상 교체 후에는 이미 임시 파일이 존재하지 않음
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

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