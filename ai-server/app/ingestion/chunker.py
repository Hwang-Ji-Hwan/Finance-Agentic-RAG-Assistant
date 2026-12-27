def chunk_page(page: dict, size: int = 600, overlap: int = 100) -> list[dict]:
    """페이지 원문을 일정 크기의 청크로 분할한다."""

    # 잘못된 Chunk Size와 Overlap이 입력되면 오류를 발생시킴
    if not (0 <= overlap < size):
        raise ValueError("0 <= overlap < size 조건을 만족해야 합니다.")

    text = page["text"]

    if not text.strip():
        return []

    # 청크 저장 리스트
    chunks = []

    # 청크 시작 위치
    start = 0

    # 원문을 순회하며 청크 생성
    while start < len(text):
        # 청크 종료 위치 계산
        end = min(len(text), start + size)

        # 청크 텍스트 추출
        content = text[start:end]

        # 청크 메타데이터
        # 청크 메타데이터 생성
        chunk = {
            "chunk_id": f"{page["document_id"]}:{page["page_number"]}:{start}",
            "document_id": page["document_id"],
            "page_number": page["page_number"],
            "source_url": page["source_url"],
            "start": start,
            "end": end,
            "text": content,
        }

        # 청크 리스트에 추가
        chunks.append(chunk)

        if len(text) == end:
            break

        # 다음 청크 시작 위치 계산
        start = end - overlap

    return chunks

