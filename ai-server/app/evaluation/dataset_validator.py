from decimal import Decimal, DecimalException
from pathlib import Path

from app.evaluation.dataset_loader import load_ground_truth

# Ground Truth 필수 필드 목록
REQUIRED_FIELDS = {
    "question_id",
    "question",
    "split",
    "type",
    "expected_answer",
    "evidence",
    "allowed_tools",
    "expected_tools",
    "should_abstain",
    "expected_calculation",
}

SPLITS = {"unassigned", "train", "dev", "validation", "test"}
QUESTION_TYPES = {"single_evidence", "multi_evidence", "retrieval_calculation", "abstention"}
TOOLS = {"search_documents", "calculate"}


def validate_required_fields(record: dict) -> None:
    """평가 데이터의 필수 필드 누락 여부를 검증한다."""
    actual_fields = set(record.keys())

    missing_fields = REQUIRED_FIELDS - actual_fields

    if missing_fields:
        missing_names = ", ".join(sorted(missing_fields))

        raise ValueError(f"필수 필드 누락: {missing_names}")


def _require_text(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field}는 비어 있지 않은 문자열이어야 합니다.")


def _validate_evidence(items: list, kind: str) -> None:
    if kind == "abstention" and items:
        raise ValueError("abstention의 evidence는 비어 있어야 합니다.")
    if kind == "single_evidence" and len(items) != 1:
        raise ValueError("single_evidence에는 근거가 정확히 1개 필요합니다.")
    if kind == "multi_evidence" and len(items) < 2:
        raise ValueError("multi_evidence에는 근거가 2개 이상 필요합니다.")
    if kind == "retrieval_calculation" and not items:
        raise ValueError("retrieval_calculation에는 evidence가 필요합니다.")

    for i, item in enumerate(items):
        path = f"evidence[{i}]"
        if not isinstance(item, dict):
            raise ValueError(f"{path}는 객체여야 합니다.")
        for field in ("document_id", "text"):
            _require_text(item.get(field), f"{path}.{field}")
        page = item.get("page_number")
        if type(page) is not int or page < 1:
            raise ValueError(f"{path}.page_number는 양의 정수여야 합니다.")
        relevance = item.get("relevance")
        if type(relevance) is not int or relevance < 0:
            raise ValueError(f"{path}.relevance는 0 이상의 정수여야 합니다.")


def _validate_tools(record: dict) -> None:
    for field in ("allowed_tools", "expected_tools"):
        for tool in record[field]:
            if not isinstance(tool, str) or tool not in TOOLS:
                raise ValueError(f"{field}에 지원하지 않는 도구가 있습니다: {tool!r}")
    expected = record["expected_tools"]
    if not set(expected).issubset(record["allowed_tools"]):
        raise ValueError("expected_tools에 허용되지 않은 도구가 있습니다.")
    if record["type"] == "retrieval_calculation":
        if not {"search_documents", "calculate"}.issubset(expected):
            raise ValueError("계산 질문의 expected_tools에는 검색과 계산이 필요합니다.")


def _decimal(value: object, field: str) -> Decimal:
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        try:
            number = Decimal(str(value))
            if number.is_finite():
                return number
        except DecimalException:
            pass
    raise ValueError(f"expected_calculation.{field}는 유한한 숫자여야 합니다.")


def _validate_calculation(calc: object, kind: str) -> None:
    if kind != "retrieval_calculation":
        if calc is not None:
            raise ValueError("계산 질문 외에는 expected_calculation이 null이어야 합니다.")
        return
    if not isinstance(calc, dict):
        raise ValueError("expected_calculation은 객체여야 합니다.")
    if calc.get("operation") != "simple_interest_future_value":
        raise ValueError("지원하지 않는 expected_calculation.operation입니다.")
    _require_text(calc.get("unit"), "expected_calculation.unit")
    inputs = calc.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("expected_calculation.inputs는 객체여야 합니다.")
    principal = _decimal(inputs.get("principal"), "inputs.principal")
    rate = _decimal(inputs.get("annual_rate"), "inputs.annual_rate")
    years = inputs.get("years")
    if type(years) is not int or years <= 0:
        raise ValueError("expected_calculation.inputs.years는 양의 정수여야 합니다.")
    result = _decimal(calc.get("expected_result"), "expected_result")
    try:
        if result != principal * (1 + rate * years):
            raise ValueError("expected_calculation.expected_result가 단리 계산과 다릅니다.")
    except DecimalException as exc:
        raise ValueError("expected_calculation의 계산 범위를 초과했습니다.") from exc


def validate_record(record: dict) -> None:
    """한 질문의 필드와 질문 유형별 정합성을 검증한다."""
    validate_required_fields(record)
    for field in ("question_id", "question", "split", "type", "expected_answer"):
        _require_text(record[field], field)
    for field in ("evidence", "allowed_tools", "expected_tools"):
        if not isinstance(record[field], list):
            raise ValueError(f"{field}는 리스트여야 합니다.")
    if record["split"] not in SPLITS:
        raise ValueError(f"지원하지 않는 split: {record['split']}")
    kind = record["type"]
    if kind not in QUESTION_TYPES:
        raise ValueError(f"지원하지 않는 type: {kind}")
    if record["should_abstain"] is not (kind == "abstention"):
        raise ValueError("should_abstain은 abstention일 때만 true인 불리언이어야 합니다.")
    _validate_evidence(record["evidence"], kind)
    _validate_tools(record)
    _validate_calculation(record["expected_calculation"], kind)


def validate_dataset(records: list[dict]) -> None:
    """JSONL 순서대로 검증하고 첫 오류의 줄 번호를 표시한다."""
    if not records:
        raise ValueError("평가 데이터가 비어 있습니다.")
    seen = {}
    for line, record in enumerate(records, start=1):
        try:
            validate_record(record)
        except ValueError as exc:
            raise ValueError(f"{line}번째 줄: {exc}") from exc
        question_id = record["question_id"].strip()
        if question_id in seen:
            raise ValueError(
                f"{line}번째 줄: question_id 중복 {question_id} (최초 {seen[question_id]}번째 줄)"
            )
        seen[question_id] = line


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[3]
    records = load_ground_truth(project_root / "evaluation/datasets/ground_truth.jsonl")
    validate_dataset(records)
    for record in records:
        print(f"[검증 성공] {record['question_id']}")
    print(f"전체 {len(records)}개 검증 완료")
