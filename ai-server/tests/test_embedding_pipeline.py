import json
from unittest.mock import Mock

import numpy as np
import pytest

from app.retrieval import build_embeddings as pipeline
from app.retrieval.embedding_model import embed_documents, embed_query


@pytest.fixture
def chunks():
    return [{"chunk_id": "A", "text": "금리"}, {"chunk_id": "B", "text": "단리"}]


def test_batch_order_and_options(chunks):
    model = Mock()
    model.encode.return_value = np.eye(2)
    result = embed_documents(chunks, model, batch_size=1)
    args, opts = model.encode.call_args
    assert args[0] == ["passage: 금리", "passage: 단리"]
    assert opts["batch_size"] == 1
    assert opts["normalize_embeddings"] and opts["convert_to_numpy"]
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, np.eye(2))


@pytest.mark.parametrize("batch", [0, -1])
def test_invalid_batch(chunks, batch):
    with pytest.raises(ValueError):
        embed_documents(chunks, Mock(), batch)


def test_empty_documents():
    with pytest.raises(ValueError):
        embed_documents([], Mock())


def test_query_vector():
    model = Mock()
    model.encode.return_value = np.ones(384)
    result = embed_query("금리?", model)
    args, opts = model.encode.call_args
    assert args[0] == "query: 금리?"
    assert opts["normalize_embeddings"] and opts["convert_to_numpy"]
    assert result.shape == (384,) and result.dtype == np.float32


def test_empty_query():
    with pytest.raises(ValueError):
        embed_query(" \n", Mock())


def test_dynamic_shape():
    pipeline.validate_embeddings(np.eye(2, 3, dtype=np.float32), 2, 3)


@pytest.fixture
def vectors():
    x = np.zeros((1876, 384), dtype=np.float32)
    x[:, 0] = 1
    return x


@pytest.mark.parametrize("count,dim", [(1875, 384), (1876, 768)])
def test_reject_wrong_shape(vectors, count, dim):
    with pytest.raises(ValueError):
        pipeline.validate_embeddings(vectors, count, dim)


def test_reject_wrong_dtype(vectors):
    with pytest.raises((TypeError, ValueError)):
        pipeline.validate_embeddings(vectors.astype(np.float64), *vectors.shape)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 0, 2])
def test_invalid_values(vectors, value):
    vectors[-1, 0] = value
    with pytest.raises(ValueError):
        pipeline.validate_embeddings(vectors, *vectors.shape)


def test_reject_metadata_mismatch(tmp_path, chunks):
    with pytest.raises(ValueError):
        pipeline.save_embeddings(np.eye(3), chunks, tmp_path, {})


def test_round_trip(tmp_path, chunks):
    vectors = np.eye(2, dtype=np.float32)
    config = {"chunk_count": 2, "embedding_dim": 2}
    pipeline.save_embeddings(vectors, chunks, tmp_path, config)
    np.testing.assert_array_equal(np.load(tmp_path / "embeddings.npy", allow_pickle=False), vectors)
    lines = (tmp_path / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    assert list(map(json.loads, lines)) == [dict(c, embedding_index=i) for i, c in enumerate(chunks)]
    assert json.loads((tmp_path / "embedding_config.json").read_text()) == config


@pytest.fixture
def run_pipeline(tmp_path, monkeypatch, chunks):
    model = Mock(max_seq_length=512, device="cpu")
    model.get_embedding_dimension.return_value = 2
    model.get_sentence_embedding_dimension.return_value = 2
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "load_chunk", lambda path: chunks)
    monkeypatch.setattr(pipeline, "load_embedding_model", lambda: model)
    monkeypatch.setattr(pipeline, "embed_documents", Mock(return_value=np.eye(2, dtype=np.float32)))
    return model


def test_single_overflow_stops_before_encoding(run_pipeline):
    run_pipeline.tokenizer.encode.return_value = [0] * 513
    run_pipeline.tokenizer.encode.side_effect = [[0] * 513, [0]]
    with pytest.raises(ValueError):
        pipeline.build_embeddings()
    pipeline.embed_documents.assert_not_called()


def test_pipeline_validation_arguments(run_pipeline, monkeypatch):
    run_pipeline.tokenizer.encode.return_value = [0]
    check = Mock()
    monkeypatch.setattr(pipeline, "validate_embeddings", check)
    monkeypatch.setattr(pipeline, "save_embeddings", Mock())
    pipeline.build_embeddings()
    check.assert_called_once_with(embeddings=pipeline.embed_documents.return_value,
                                  expected_count=2, expected_dim=2)
