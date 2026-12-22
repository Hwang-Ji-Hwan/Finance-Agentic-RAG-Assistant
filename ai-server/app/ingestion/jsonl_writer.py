import json
from pathlib import Path
from collections.abc import Iterable

def save_jsonl(
        records: Iterable[dict],
        output_path: Path
) -> int:
    """데이터를 JSONL 형식으로 저장한다."""

    # 출력 디렉터리가 존재하지 않으면 생성
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 저장된 데이터 개수
    count = 0

    # UTF-8 인코딩으로 JSONL 파일을 열고, 각 레코드를 한 줄씩 저장
    with output_path.open("w", encoding="utf-8") as file:

        # Generator를 순회하면서 데이터를 하나씩 전달 받는다.
        for record in records:

            # JSON 문자열을 직렬화
            json_line = json.dumps(record, ensure_ascii=False)

            # json_line 문자열 뒤에 즐바꿈 문자를 더해서 저장
            file.write(json_line + "\n")

            count += 1
        
    return count
    
if __name__ == "__main__":

    from app.ingestion.source_loader import load_sources
    from app.ingestion.file_validator import validate_file
    from app.ingestion.pdf_parser import extract_pdf

    project_root = Path(__file__).resolve().parents[3]

    csv_path = project_root / "data" / "sources.csv"
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"

    # STEP 1. CSV 읽기
    sources = load_sources(csv_path)

    for source in sources:

        pdf_path = raw_dir / source["file_name"]

        # STEP 2. 파일 무결성 검증
        if not validate_file(pdf_path, source["file_hash"]):
            print(f"파일 검증 실패: {source['title']}")
            continue

        # STEP 3. PDF Generator 생성
        pages = extract_pdf(
            pdf_path=pdf_path,
            document_id=source["document_id"],
            source_url=source["source_url"]
        )

        # 출력 파일 경로 생성
        output_path = (
            processed_dir / f"{source['document_id']}.jsonl"
        )

        # STEP 4. JSONL 저장
        saved_count = save_jsonl(pages, output_path)

        # 결과 출력
        print("=" * 50)
        print(f"문서 ID: {source['document_id']}")
        print(f"저장 경로: {output_path}")
        print(f"저장 건수: {saved_count}")
        print(f"검증 결과: {saved_count == source['page_count']}")