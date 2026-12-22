from pathlib import Path
from collections.abc import Iterable

import pymupdf

def extract_pdf(
        pdf_path: Path,
        document_id: str,
        source_url: str
) -> Iterable[dict]:
    """PDF에서 페이지별 텍스트와 메타데이터를 추출한다."""

    # 파일 존재 여부 확인
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 파일을 찾을 수 없습니다: {pdf_path}")
    
    # with 문을 사용해서 PDF 파일을 열고, doucment 객체에 할당
    with pymupdf.open(pdf_path) as doucument:

        # page_number에는 순번(1번 부터), page에는 페이지 객체가 할당된다.
        for page_number, page in enumerate(doucument, start=1):

            # 페이지에 텍스트를 추출
            text = page.get_text().strip()

            # 추출한 텍스트의 문자 수를 계산
            char_count = len(text)

            # 텍스트가 비어있는지 확인
            is_empty = not text

            # 페이지별 메타데이터를 딕셔너리로 구성
            page_data = {
                "document_id": document_id,
                "source_url": source_url,
                "page_number": page_number,
                "text": text,
                "char_count": char_count,
                "is_empty": is_empty
            }

            # 페이지별 데이터를 yield로 반환
            yield page_data

if __name__ == "__main__":

    from app.ingestion.source_loader import load_sources
    from app.ingestion.file_validator import validate_file

    project_root = Path(__file__).resolve().parents[3]

    csv_path = project_root / "data" / "sources.csv"
    raw_dir = project_root / "data" / "raw"

    # STEP 1. 문서 메타데이터 읽기
    sources = load_sources(csv_path)

    for source in sources:

        pdf_path = raw_dir / source["file_name"]

        # STEP 2. 파일 무결성 검증
        if not validate_file(pdf_path, source["file_hash"]):
            print(f"무결성 검증 실패: {source['title']}")
            continue

        print("=" * 50)
        print(f"문서명: {source['title']}")

        # 통계 변수 초기화
        total_pages = 0
        empty_pages = 0
        total_chars = 0

        # STEP 3. Generator 객체 생성
        pages = extract_pdf(
            pdf_path=pdf_path,
            document_id=source["document_id"],
            source_url=source["source_url"]
        )

        # 페이지별 데이터 순차 처리
        for page_data in pages:

            total_pages += 1
            total_chars += page_data["char_count"]

            if page_data["is_empty"]:
                empty_pages += 1

        # 파싱 결과 출력
        print(f"전체 페이지: {total_pages}")
        print(f"빈 페이지: {empty_pages}")
        print(f"텍스트 추출 페이지: {total_pages - empty_pages}")
        print(f"전체 문자 수: {total_chars:,}")

        # CSV에 기록된 페이지 수와 실제 페이지 수 비교
        print(f"페이지 수 일치: {total_pages == source['page_count']}")