# AI 서버 개발 환경

저장소 루트에서 다음 명령을 실행한다. uv가 Python 3.12와 개발 의존성을 관리한다.

```bash
cd ai-server
uv sync --locked
uv run --locked python --version
uv run --locked pytest -q
```

가상환경은 `.venv`에 생성된다. IDE에서는 `ai-server/.venv/bin/python`을 선택한다.
W01 테스트는 메모리에서 생성한 PDF의 텍스트 추출과 코사인 유사도 계산을 확인한다. 외부 PDF와 API 키는 필요 없다.

실행 의존성은 `uv add 패키지명`, 개발 도구는 `uv add --dev 패키지명`으로 추가한다.
변경된 `pyproject.toml`과 `uv.lock`은 함께 커밋한다.

## PDF Ingestion

### 1. 개요

금융 PDF에서 페이지별 텍스트와 메타데이터를 추출하여 JSONL 형식으로 저장한다. 추출된 데이터는 이후 RAG 파이프라인의 Chunking 및 Embedding 과정에서 활용한다. 검색 결과의 근거가 되는 원본 문서와 페이지를 추적할 수 있도록 출처 정보를 유지한다.

### 2. 처리 흐름

```text
sources.csv
    ↓
PDF 파일 무결성 검증 (SHA-256)
    ↓
임시파일 생성
    ↓
PDF에서 페이지별 텍스트 및 메타데이터를 추출 (Generator)
    ↓
추출된 데이터를 임시 파일에 JSONL 형식으로 순차 저장
    ↓
저장된 JSONL 레코드 수와 sources.csv의 page_count를 비교
    ↓
검증 성공 시 임시 파일로 최종 JSONL 파일 교체 (Atomic Write)
    ↓
JSONL 파일 생성
```

### 3. 입력 데이터

저장소 루트의 [data/sources.csv](../data/sources.csv)에 처리할 문서를 한 행씩 등록한다.
원본 PDF는 저장소에 포함되어 있지 않으므로 각 행의 `source_url`에서 PDF를 내려받아
`file_name`과 동일한 이름으로 `data/raw/`에 저장한다.

```text
data/
├── sources.csv   # 문서별 출처, 파일명, SHA-256 해시, 페이지 수
├── raw/          # 원본 PDF
└── processed/    # 실행 후 생성되는 문서별 JSONL 파일
```

처리 전에는 PDF의 SHA-256 해시를 `file_hash`와 비교한다. 값이 다르면 해당 문서의
처리를 중단하므로 내려받은 PDF가 CSV에 등록된 버전과 일치하는지 확인한다.
추출한 JSONL 행 수가 `page_count`와 일치하면 결과를 `data/processed/<document_id>.jsonl`에 저장한다.

### 4. 실행 방법

개발 환경을 설정하고 원본 PDF를 준비한 뒤 `ai-server` 디렉터리에서 실행한다.

```bash
uv run --locked python -m app.ingestion.run_ingestion
```

### 5. 출력 데이터

```json
    {
        "document_id": 문서 id,
        "source_url": 원본 url,
        "page_number": 페이지 번호,
        "text": 텍스트 내용,
        "char_count": 단어 개수,
        "is_empty": 텍스트 존재 유무
    }
```

### 6. 실행 결과

| 문서 ID | 문서명                        | 페이지 수 | 처리 결과 |
| ------- | ----------------------------- | --------: | --------- |
| DOC001  | 경제금융용어 800선            |       428 | 성공      |
| DOC002  | 대학생을 위한 실용금융(제3판) |       394 | 성공      |
| 합계    |                               |       822 | 전체 성공 |

### 7. 사용 기술

| 적용 기술    | 설계 목적                             |
| ------------ | ------------------------------------- |
| SHA-256      | 원본 파일 무결성 검증                 |
| Generator    | 대용량 PDF 처리 시 메모리 사용량 절감 |
| JSONL        | 페이지 단위 데이터 저장 및 순차 처리  |
| Atomic Write | 장애 발생 시 기존 데이터 보존         |
