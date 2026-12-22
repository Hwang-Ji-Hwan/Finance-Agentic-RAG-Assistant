from pathlib import Path
from collections.abc import Generator

import pymupdf

def extract_pdf(
        pdf_path: Path,
        document_id: str,
        source_url: str
) -> Generator[dict, None, None]:
    """PDF에서 페이지별 텍스트와 메타데이터를 추출한다."""

    # 파일 존재 여부 확인
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 파일을 찾을 수 없습니다: {pdf_path}")
    
    # with 문을 사용해서 PDF 파일을 열고, doucment 객체에 할당
    with pymupdf.open(pdf_path) as document:

        # page_number에는 순번(1번 부터), page에는 페이지 객체가 할당된다.
        for page_number, page in enumerate(document, start=1):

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