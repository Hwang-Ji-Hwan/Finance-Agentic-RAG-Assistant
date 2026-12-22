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