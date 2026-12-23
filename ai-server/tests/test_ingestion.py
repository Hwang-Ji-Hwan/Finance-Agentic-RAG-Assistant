import hashlib
import json
from pathlib import Path

import pymupdf
import pytest
import errno

from unittest.mock import Mock

from app.ingestion import run_ingestion
from app.ingestion.run_ingestion import process_document

@pytest.fixture
def sample_document(tmp_path):
    """테스트용 PDF와 문서 메타데이터를 생성한다."""
    # 1. Arrange - 테스트 데이터 준비

    # 테스트용 디렉터리 경로 생성
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"

    # 원본 PDF를 저장할 디렉터리 생성
    raw_dir.mkdir()

    # 테스트용 PDF 경로
    pdf_path = raw_dir / "sample.pdf"

    # 테스트용 PDF를 직접 생성
    with pymupdf.open() as document:

        # 새로운 페이지 생성
        page = document.new_page()

        # 페이지에 테스트 문자열 삽입
        page.insert_text((50, 50), "Finance RAG")

        # PDF 파일 저장
        document.save(pdf_path)
    
    # 테스트용 SHA-256 생성
    file_hash = hashlib.sha256(
        pdf_path.read_bytes()
    ).hexdigest()

    # 테스트용 문서 메타데이터
    source = {
        "document_id": "TEST001",
        "file_name": "sample.pdf",
        "source_url": "https://example.com/sample.pdf",
        "file_hash": file_hash,
        "page_count": 1
    }

    return source, raw_dir, processed_dir

def test_process_document_success(sample_document):
    """정상 PDF를 처리하면 올바른 JSONL 파일이 생성되는지 검증한다."""

    source, raw_dir, processed_dir = sample_document

    # 2. Act - 테스트 대상 실행
    saved_count = process_document(source, raw_dir, processed_dir)

    # 3. Assert - 결과 검증

    # 생성될 것으로 예상하는 JSONL 파일 경로
    output_path = processed_dir / "TEST001.jsonl"

    assert saved_count == 1
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    
    text = output_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    assert len(lines) == 1

    record = json.loads(lines[0])

    assert record["document_id"] == "TEST001"
    assert record["page_number"] == 1
    assert record["text"] == "Finance RAG"
    assert record["char_count"] == 11
    assert record["is_empty"] is False
    assert record["source_url"] == "https://example.com/sample.pdf"

def test_file_not_found(sample_document):
    """원본 PDF가 존재하지 않으면 예외가 발생해야 한다."""

    # 1. Arrange - 테스트 환경 준비

    # Fixture에서 전달받은 데이터를 Unpacking한다.
    source, raw_dir, processed_dir = sample_document

    # 테스트용 PDF의 전체 경로를 생성
    pdf_path = raw_dir / source["file_name"]

    # 의도적으로 PDF 파일을 삭제함
    pdf_path.unlink()

    # 최종 JSONL 출력 경로를 생성함
    output_path = processed_dir / f"{source['document_id']}.jsonl"

    # 2. Act & Assert - 예외 발생 검증
    with pytest.raises(FileNotFoundError, match=r"^파일을 찾을 수 없습니다:"):
        process_document(source, raw_dir, processed_dir)
    
    assert not output_path.exists()

def test_invalid_file_hash(sample_document):
    """파일 해시값이 일치하지 않으면 예외가 발생해야 한다."""
    source, raw_dir, processed_dir = sample_document

    source["file_hash"] = "0" * 64

    output_path = processed_dir / f"{source['document_id']}.jsonl"

    with pytest.raises(ValueError, match="파일 무결성 검증 실패"):
        process_document(source, raw_dir, processed_dir)
    
    assert not output_path.exists()

def test_page_count_mismatch(sample_document):
    """실제 PDF 페이지 수와 메타데이터의 페이지 수가 다르면 예외가 발생해야 한다."""
    source, raw_dir, processed_dir = sample_document

    source["page_count"] = 999

    output_path = processed_dir / f"{source['document_id']}.jsonl"

    with pytest.raises(ValueError, match="저장된 페이지 수"):
        process_document(source, raw_dir, processed_dir)
    
    # 임시 .temp 파일도 남아 있지 않은지 확인
    files = list(processed_dir.glob("*.temp"))

    assert not output_path.exists()
    assert not files, f"임시 파일이 남아 있습니다: {files}"

def test_preserve_existing_file(sample_document):
    """재처리 실패 시 기존 정상 JSONL 파일이 보존되어야 한다."""
    source, raw_dir, processed_dir = sample_document

    process_document(source, raw_dir, processed_dir)

    output_path = processed_dir / "TEST001.jsonl"

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    original_content = output_path.read_bytes()

    source["page_count"] = 999
    source["source_url"] = "https://example.com/updated.pdf"

    with pytest.raises(ValueError, match="저장된 페이지 수"):
        process_document(source, raw_dir, processed_dir)

    current_content = output_path.read_bytes()

    assert original_content == current_content

    files = list(processed_dir.glob("*.temp"))
    assert not files, f"임시 파일이 남아 있습니다: {files}"

def test_disk_full_error(sample_document, monkeypatch):
    """디스크 용량 부족 시 기존 정상 파일을 보존해야 한다."""

    # 1. Arrange - 테스트 데이터 준비
    source, raw_dir, processed_dir = sample_document

    # 최초 정상 처리
    process_document(source, raw_dir, processed_dir)

    output_path = processed_dir / f"{source['document_id']}.jsonl"

    # 최초 정상 파일 확인
    assert output_path.exists()
    assert output_path.stat().st_size > 0 

    # 기존 정상 데이터 보관
    original_content = output_path.read_bytes()

    # 재처리하려는 데이터의 출처 변경
    source["source_url"] = "https://example.com/updated.pdf"

    # Mock 객체 생성
    mock_save = Mock(
        side_effect=OSError(
            errno.ENOSPC,
            "No space left on device"
        )
    )

    monkeypatch.setattr(
        run_ingestion,
        "save_jsonl",
        mock_save
    )

    # 3. Act - 장애발생
    with pytest.raises(OSError) as exc_info:
        process_document(source, raw_dir, processed_dir)

    assert output_path.exists()

    current_content = output_path.read_bytes()

    # 4. Assert - 결과 검증
    assert exc_info.value.errno == errno.ENOSPC
    mock_save.assert_called_once()
    assert original_content == current_content

    files = list(processed_dir.glob("*.temp"))
    assert not files, f"임시 파일이 남아 있습니다: {files}"

def test_replace_failure(sample_document, monkeypatch):
    """최종 파일 교체 실패 시 기존 정상 파일을 보존해야한다."""

    # 1. Arrange - 테스트 데이터 준비
    source, raw_dir, processed_dir = sample_document

    # 최초 정상 처리
    process_document(source, raw_dir, processed_dir)

    output_path = processed_dir / f"{source['document_id']}.jsonl"

    assert output_path.exists()
    assert output_path.stat().st_size > 0 

    # 기존 정상 데이터 보관
    original_content = output_path.read_bytes()

    # 재처리할 데이터의 출처 변경
    source["source_url"] = "https://example.com/updated.pdf"

    # 2. Mock - 파일 교체 장애 준비
    mock_replace = Mock(side_effect=PermissionError(errno.EACCES, "PermissionError"))
    monkeypatch.setattr(Path, "replace", mock_replace)

    # 3. Act - 장애발생
    with pytest.raises(PermissionError) as exc_info:
        process_document(source, raw_dir, processed_dir)

    assert output_path.exists()
    current_content = output_path.read_bytes()
    
    # 4. Assert - 결과 검증
    assert exc_info.value.errno == errno.EACCES
    mock_replace.assert_called_once()
    assert original_content == current_content
    files = list(processed_dir.glob("*.temp"))
    assert not files, f"임시 파일이 남아 있습니다: {files}"

def test_generator_failure(sample_document, monkeypatch):
    """Generator 순회 중 장애 발생 시 기존 정상 파일을 보존해야 한다."""

    # 1. Arrange - 테스트 데이터 준비
    source, raw_dir, processed_dir = sample_document

    # 최초 정상 처리
    process_document(source, raw_dir, processed_dir)

    output_path = processed_dir / f"{source['document_id']}.jsonl"

    assert output_path.exists()
    assert output_path.stat().st_size > 0 

    # 기존 정상 데이터 보관
    original_content = output_path.read_bytes()

    # 재처리할 데이터의 출처 변경
    source["source_url"] = "https://example.com/updated.pdf"

    # 2. 테스트용 Generator 구현
    def fake_extract_pdf(pdf_path, document_id, source_url):
        test_text = "Test Message"

        page_data = {
                "document_id": document_id,
                "source_url": source_url,
                "page_number": 1,
                "text": test_text.strip(),
                "char_count": len(test_text),
                "is_empty": False
            }
        yield page_data
        raise RuntimeError("PDF 파싱 실패")
    
    monkeypatch.setattr(run_ingestion, "extract_pdf", fake_extract_pdf)

    with pytest.raises(RuntimeError, match="PDF 파싱 실패"):
        process_document(source, raw_dir, processed_dir)

    assert output_path.exists()
    current_content = output_path.read_bytes()

    assert original_content == current_content
    files = list(processed_dir.glob("*.temp"))
    assert not files, f"임시 파일이 남아 있습니다: {files}"

def test_generator_cleanup(sample_document, monkeypatch):
    """저장 중 장애 발생 시 Generator가 명시적으로 정리되어야 한다."""
    
    # 1. Arrange - 테스트 데이터 준비
    source, raw_dir, processed_dir = sample_document

    # Generator 종료 여부를 확인하는 변수
    closed = False

    # 2. 테스트용 Generator 구현
    def fake_extract_pdf():
        nonlocal closed

        try:
            yield {"page_number": 1}
            yield {"page_number": 2}

        finally:
            closed = True

    # 3. 저장 중 장애를 발생시키는 함수 구현
    def fake_save_jsonl(records, output_path):
        next(records)
        raise RuntimeError("JSONL 저장 실패")
    
    # 4. Generator 참조 유지
    generator = fake_extract_pdf()

    mock_extract = Mock(return_value=generator)

    monkeypatch.setattr(run_ingestion, "extract_pdf", mock_extract)
    monkeypatch.setattr(run_ingestion, "save_jsonl", fake_save_jsonl)

    # 5. 장애 발생
    with pytest.raises(RuntimeError, match="JSONL 저장 실패"):
        process_document(source, raw_dir, processed_dir)
    
    mock_extract.assert_called_once()
    assert closed is True
    files = list(processed_dir.glob("*.temp"))
    assert not files, f"임시 파일이 남아 있습니다: {files}"

def test_process_document_idempotency(sample_document):
    """동일한 문서를 반복 처리해도 동일한 결과를 유지해야 한다."""

    # 1. Arrange - 테스트 데이터 준비
    source, raw_dir, processed_dir = sample_document
    original_count = process_document(source, raw_dir, processed_dir)
    output_path = processed_dir / f"{source['document_id']}.jsonl"

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    # 기존 정상 데이터 보관
    original_content = output_path.read_bytes()

    # 실제 라인 수와 page_count 비교
    lines = original_content.splitlines()
    assert len(lines) == source["page_count"]

    for _ in range(2):
        current_count = process_document(source, raw_dir, processed_dir)
        
        assert current_count == original_count == source["page_count"]
        assert output_path.exists()

        current_content = output_path.read_bytes()
        assert current_content == original_content

        assert len(current_content.splitlines()) == source["page_count"]

    jsonl_files = list(processed_dir.glob("*.jsonl"))
    assert len(jsonl_files) == 1

    files = list(processed_dir.glob("*.temp"))
    assert not files, f"임시 파일이 남아 있습니다: {files}"


        