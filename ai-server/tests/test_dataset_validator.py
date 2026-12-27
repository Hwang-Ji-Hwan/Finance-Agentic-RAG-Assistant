from pathlib import Path

import pytest

from app.evaluation.dataset_loader import load_ground_truth
from app.evaluation.dataset_validator import validate_dataset, validate_record

DATA = Path(__file__).resolve().parents[2] / "evaluation/datasets/ground_truth.jsonl"


@pytest.fixture
def questions():
    return {row["question_id"]: row for row in load_ground_truth(DATA)}


def test_ground_truth():
    validate_dataset(load_ground_truth(DATA))


def test_empty_dataset():
    with pytest.raises(ValueError, match="비어"):
        validate_dataset([])


def test_missing_fields_with_line_number(questions):
    row = questions["Q002"]
    del row["question_id"], row["question"]
    with pytest.raises(ValueError, match="2번째 줄: 필수 필드 누락: question, question_id"):
        validate_dataset([questions["Q001"], row])


def test_duplicate_id(questions):
    row = questions["Q001"]
    with pytest.raises(ValueError, match="2번째 줄.*중복 Q001.*1번째 줄"):
        validate_dataset([row, dict(row, question_id=" Q001 ")])


@pytest.mark.parametrize("qid, field, value, error", [
    ("Q001", "question", 123, "question"),
    ("Q001", "expected_answer", "   ", "expected_answer"),
    ("Q001", "question_id", "", "question_id"),
    ("Q001", "split", "unknown", "split"),
    ("Q001", "type", "unknown", "type"),
    ("Q001", "should_abstain", 0, "should_abstain"),
    ("Q005", "should_abstain", False, "should_abstain"),
    ("Q005", "evidence", [{}], "abstention"),
    ("Q001", "evidence", None, "리스트"),
    ("Q001", "evidence", [], "single_evidence"),
    ("Q001", "evidence", [None], "객체"),
    ("Q003", "evidence", [{}], "multi_evidence"),
    ("Q004", "evidence", [], "retrieval_calculation"),
    ("Q001", "allowed_tools", {}, "리스트"),
    ("Q001", "expected_tools", [3], "지원하지 않는 도구"),
    ("Q001", "allowed_tools", ["unknown"], "지원하지 않는 도구"),
    ("Q001", "expected_tools", ["calculate"], "허용되지 않은"),
    ("Q004", "expected_tools", ["search_documents"], "검색과 계산"),
    ("Q001", "expected_calculation", {}, "null"),
    ("Q004", "expected_calculation", None, "객체"),
])
def test_invalid_record(questions, qid, field, value, error):
    with pytest.raises(ValueError, match=error):
        validate_record({**questions[qid], field: value})


@pytest.mark.parametrize("field, value", [
    ("document_id", ""), ("text", None), ("page_number", True),
    ("page_number", 0), ("relevance", -1), ("relevance", "3"),
])
def test_invalid_evidence(questions, field, value):
    row = questions["Q001"]
    row["evidence"][0][field] = value
    with pytest.raises(ValueError, match=field):
        validate_record(row)


@pytest.mark.parametrize("field, value", [
    ("operation", "unknown"), ("inputs", []), ("unit", " "),
    ("principal", "NaN"), ("annual_rate", "5%"), ("years", True),
    ("years", 0), ("expected_result", "1100001"),
])
def test_invalid_calculation(questions, field, value):
    row = questions["Q004"]
    calc = row["expected_calculation"]
    target = calc["inputs"] if field in calc["inputs"] else calc
    target[field] = value
    with pytest.raises(ValueError, match=field):
        validate_record(row)
