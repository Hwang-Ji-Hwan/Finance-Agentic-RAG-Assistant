import pytest

from app.ingestion.chunker import chunk_page


def page(text):
    """테스트용 본문과 출처 정보를 담은 페이지를 생성한다."""
    return dict(document_id="DOC001", page_number=22, source_url="https://example.org", text=text)


@pytest.mark.parametrize("size, overlap", [(0, 0), (5, -1), (5, 5), (5, 6)])
def test_invalid_settings(size, overlap):
    """청크 크기나 겹침 길이가 유효하지 않으면 예외가 발생해야 한다."""
    with pytest.raises(ValueError):
        chunk_page(page("본문"), size, overlap)


@pytest.mark.parametrize("text", ["", " \n "])
def test_empty(text):
    """본문이 비어 있거나 공백만 있으면 빈 리스트를 반환해야 한다."""
    assert chunk_page(page(text)) == []


@pytest.mark.parametrize("text", ["금리", "가산금리란"])
def test_single_chunk(text):
    """본문 길이가 청크 크기 이하이면 원문 그대로 하나의 청크를 생성해야 한다."""
    chunks = chunk_page(page(text), 5, 2)
    assert [c["text"] for c in chunks] == [text]


def test_overlap_and_source():
    """청크의 겹침 구간과 위치, ID의 고유성, 출처 정보 보존 여부를 검증한다."""
    source = page("가나다라마바사아자차")
    chunks = chunk_page(source, 5, 2)
    assert [c["text"] for c in chunks] == ["가나다라마", "라마바사아", "사아자차"]
    assert [(c["start"], c["end"]) for c in chunks] == [(0, 5), (3, 8), (6, 10)]
    assert len({c["chunk_id"] for c in chunks}) == 3
    for c in chunks:
        for key in ("document_id", "page_number", "source_url"):
            assert c[key] == source[key]


def test_no_overlap_preserves_formula():
    """겹침 없이 분할한 청크를 이어 붙이면 수식을 포함한 원문이 복원되어야 한다."""
    text = "단리\nFV = PV × [1 + (r × n)]"
    chunks = chunk_page(page(text), 5, 0)
    assert "".join(c["text"] for c in chunks) == text
    assert all(0 < len(c["text"]) <= 5 for c in chunks)
