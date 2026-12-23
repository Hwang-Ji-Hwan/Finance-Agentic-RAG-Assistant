from unittest.mock import Mock

import pytest

from app.ingestion import run_ingestion

def test_mock_validation_failure(monkeypatch, tmp_path):
    
    # 1. Arrange
    # 테스트용 문서 메타데이터
    source = {
        "document_id": "TEST001",
        "file_name": "sample.pdf",
        "source_url": "https://example.com/sample.pdf",
        "file_hash": "0" * 64,
        "page_count": 1
    }

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"

    # 호출했을 때 항상 False를 반환
    mock_validate = Mock(return_value=False)

    monkeypatch.setattr(
        run_ingestion,
        "validate_file",
        mock_validate
    )

    # 2. Act & Assert
    with pytest.raises(ValueError, match="파일 무결성 검증 실패"): 
        run_ingestion.process_document(source, raw_dir, processed_dir)
    
    mock_validate.assert_called_once()
