import hashlib
from pathlib import Path

def calculate_file_hash(file_path: Path) -> str:
    """파일의 SHA-256 해시값을 계산한다."""

    # 파일 존재 여부 확인
    if not file_path.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")
    
    # SHA-256 해시 객체 생성
    sha256 = hashlib.sha256()

    # PDF 파일을 바이너리 읽기 모드로 연다.
    with file_path.open("rb") as file:

        # 파일의 끝까지 반복한다.
        while True:

            # 한 번에 8192바이트씩 읽어서 chunk에 저장한다.
            chunk = file.read(8192)

            # 더이상 읽을 데이터가 없으면 break로 반복문을 종료한다.
            if not chunk:
                break

            # sha256 해시 객체에 읽은 chunk를 업데이트한다.
            # 현재 읽은 chunk를 인자로 전달한다.
            sha256.update(chunk)

    return sha256.hexdigest()  # 해시값을 16진수 문자열로 반환

def validate_file(file_path: Path, expected_hash: str) -> bool:
    """파일의 해시값을 검증한다."""

    # 파일의 실제 해시값을 계산한다.
    actual_hash = calculate_file_hash(file_path)

    # 실제 해시값과 기대 해시값을 비교하여 결과를 반환한다.
    return actual_hash == expected_hash

if __name__ == "__main__":

    # STEP 1에서 구현한 함수 가져오기
    from app.ingestion.source_loader import load_sources

    # 프로젝트 루트 경로 설정
    project_root = Path(__file__).resolve().parents[3]

    # CSV 및 PDF 디렉터리 경로 설정
    csv_path = project_root / "data" / "sources.csv"
    raw_dir = project_root / "data" / "raw"

    # CSV 데이터 읽기
    sources = load_sources(csv_path)

    # 금융 문서를 하나씩 순회한다.
    for source in sources:

        # PDF 파일 경로 생성
        file_path = raw_dir / source["file_name"]

        # CSV에 저장된 해시값 가져오기
        expected_hash = source["file_hash"]

        # 파일 무결성 검증
        is_valid = validate_file(file_path, expected_hash)

        # 결과 출력
        print("-" * 50)
        print(f"문서 ID: {source['document_id']}")
        print(f"문서명: {source['title']}")
        print(f"검증 결과: {is_valid}")