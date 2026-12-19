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
