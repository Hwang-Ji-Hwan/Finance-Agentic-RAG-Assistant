import json
from unittest.mock import Mock

import pytest

from app.evaluation import analyze_tokens as tokens
from app.retrieval import embedding_model as embedding


@pytest.mark.parametrize("cuda,mps,expected", [
    (True, True, "cuda"), (False, True, "mps"), (False, False, "cpu"),
])
def test_device(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(embedding.torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(embedding.torch.backends.mps, "is_available", lambda: mps)
    assert embedding.get_device() == expected


def test_model_loading(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(embedding, "SentenceTransformer", factory)
    monkeypatch.setattr(embedding, "get_device", lambda: "cpu")
    assert embedding.load_embedding_model("local-model") is factory.return_value
    factory.assert_called_once_with("local-model", device="cpu")


def test_query():
    assert embedding.prepare_query("금리란?") == "query: 금리란?"


def test_passage():
    assert embedding.prepare_passage("단리") == "passage: 단리"


def test_load_chunk(tmp_path):
    rows = [{"text": "단리"}, {"text": "금리"}]
    path = tmp_path / "sample.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert tokens.load_chunk(path) == rows


@pytest.mark.parametrize("limit", [512, 256])
def test_token_boundary(limit):
    model = Mock(max_seq_length=limit)
    model.tokenizer.encode.side_effect = [list(range(limit)), list(range(limit + 1))]
    chunks = [{"text": s, "chunk_id": s} for s in ("단리", "복리")]
    stats = tokens.analyze_token_lengths(chunks, model)
    model.tokenizer.encode.assert_any_call("passage: 단리", add_special_tokens=True, truncation=False)
    assert stats["overflow_ids"] == ["복리"]
    assert stats["overflow_pct"] == 50
    assert stats["overflow_count"] == 1
    assert stats["mean_tokens"] == stats["median_tokens"] == limit + 0.5
    assert (stats["min_tokens"], stats["max_tokens"]) == (limit, limit + 1)


def test_empty_tokens():
    model = Mock(max_seq_length=512)
    stats = tokens.analyze_token_lengths([], model)
    assert stats["count"] == stats["overflow_pct"] == 0
    assert stats["overflow_ids"] == []
    model.tokenizer.encode.assert_not_called()
