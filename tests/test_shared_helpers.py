"""Fonctions remontées des scripts vers src/ le 23 nov. 2026 (calcul inchangé)."""

import numpy as np
import pytest
import torch

from src.models.classifier_head import MultiLabelHead, head_scores, sigmoid_scores
from src.models.embedding_cache import EmbeddingCache, load_complete


def test_load_complete_requires_every_key_and_the_contract(tmp_path):
    path = tmp_path / "cache.npz"
    cache = EmbeddingCache(path, meta={"model": "m"})
    cache.add(["a", "b"], np.arange(6, dtype=np.float32).reshape(2, 3))
    cache.save()
    assert load_complete(path, ["b", "a"], {"model": "m"}).tolist() == [[3, 4, 5], [0, 1, 2]]
    with pytest.raises(FileNotFoundError, match="1 embedding"):
        load_complete(path, ["a", "c"], {"model": "m"})


def test_sigmoid_scores_refuses_non_finite_values():
    head = MultiLabelHead(3, 2)
    X = np.ones((4, 3), np.float32)
    s = sigmoid_scores(head, X)
    assert s.shape == (4, 2) and ((s > 0) & (s < 1)).all()
    with torch.no_grad():
        head.fc.weight.fill_(float("nan"))
    with pytest.raises(ValueError):
        sigmoid_scores(head, X)


def test_head_scores_is_reproducible_with_the_same_seed():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5)).astype(np.float32)
    y = (X[:, :2] > 0).astype(np.float32)
    a, b = head_scores(X, y, X[:5]), head_scores(X, y, X[:5])
    assert a.shape == (5, 2) and np.array_equal(a, b)


def test_quiet_scores_is_the_first_class_of_head_scores(capsys):
    from src.models.classifier_head import quiet_scores

    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 4))
    y = (X[:, :1] > 0).astype(float)
    s = quiet_scores(X, y, X[:6])
    assert np.array_equal(s, head_scores(X.astype(np.float32), y.astype(np.float32), X[:6].astype(np.float32))[:, 0])
    capsys.readouterr()
    quiet_scores(X, y, X[:6])
    assert capsys.readouterr().out == ""
