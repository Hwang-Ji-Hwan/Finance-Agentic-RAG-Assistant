import json
from pathlib import Path

def load_ground_truth(file_path: Path) -> list[dict]:
    """JSONL 형식의 Ground Truth 평가 데이터를 불러온다."""

    # 파일 존재 여부 확인
    if not file_path.exists():
        raise FileNotFoundError(
            f"평가 데이터 파일을 찾을 수 없습니다: {file_path}"
        )

    records = []

    with file_path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                raise ValueError(f"{line_number}번째 줄이 비어 있습니다.")

            try:
                record = json.loads(line)

            except json.JSONDecodeError as e:
                raise ValueError(f"{line_number}번째 줄 JSON 형식 오류: {e.msg}") from e

            # JSON 객체가 dict인지 검증
            if not isinstance(record, dict):
                raise ValueError(f"{line_number}번째 줄은 JSON 객체여야 합니다.")

            records.append(record)
    return records

if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[3]

    file_path = (
        project_root / "evaluation" / "datasets" / "ground_truth.jsonl"
    )

    records = load_ground_truth(file_path)

    print(f"전체 질문 수: {len(records)}")

    for record in records:
        print(record["question_id"], record["type"])