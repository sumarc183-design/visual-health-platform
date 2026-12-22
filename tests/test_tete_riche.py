"""Plan « tête plus riche » : apprentissage, sélection et règle de passage (données fictives)."""

import numpy as np
import pytest

from scripts.tete_riche import GAIN, GRID, MLPHead, at_sensitivity, compare, rule_met, scores, select, train_mlp


@pytest.fixture(scope="module")
def data():
    """Classes séparables seulement de façon non linéaire (XOR sur deux axes)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 16)).astype(np.float32)
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(np.float32)
    return X[:400], y[:400], X[400:], y[400:]


def test_mlp_learns_what_a_linear_head_cannot(data):
    X, y, X_val, y_val = data
    head, auroc, epoch = train_mlp(X, y, X_val, y_val, hidden=64, dropout=0.2, lr=1e-2, seed=0, epochs=30)
    assert auroc > 0.85 and 1 <= epoch <= 30
    assert scores(head, X_val).shape == (len(X_val),)
    assert isinstance(head, MLPHead)


def test_training_is_reproducible_and_keeps_the_best_epoch(data):
    X, y, X_val, y_val = data
    a = train_mlp(X, y, X_val, y_val, hidden=32, dropout=0.5, lr=1e-2, seed=3, epochs=8)
    b = train_mlp(X, y, X_val, y_val, hidden=32, dropout=0.5, lr=1e-2, seed=3, epochs=8)
    assert a[1] == b[1] and a[2] == b[2]
    assert np.allclose(scores(a[0], X_val), scores(b[0], X_val))


def test_selection_covers_the_planned_grid(data):
    X, y, X_val, y_val = data
    out = select(X, y, X_val, y_val, epochs=2)
    assert [(r["hidden"], r["dropout"], r["lr"]) for r in out["grid"]] == GRID
    best = max(out["grid"], key=lambda r: r["validation_auroc"])
    assert out["chosen"] == {k: best[k] for k in ("hidden", "dropout", "lr")}


def test_comparison_at_equal_sensitivity_and_rule():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    good, weak = y + rng.normal(0, 0.5, 500), y + rng.normal(0, 2.0, 500)
    out = compare(y, 1 / (1 + np.exp(-weak)), 1 / (1 + np.exp(-good)))
    assert out["auroc"]["B1_minus_V"] > 0
    v, b1 = out["at_sensitivity_0_90"]["V"], out["at_sensitivity_0_90"]["B1"]
    assert (
        v["sensitivity"] >= 0.9 and b1["sensitivity"] >= 0.9 and b1["false_alerts_per_100"] < v["false_alerts_per_100"]
    )
    assert at_sensitivity(y, y.astype(float))["specificity"] == 1.0
    assert rule_met({"a": {"auroc": {"B1_minus_V": GAIN}}, "b": {"auroc": {"B1_minus_V": GAIN}}})
    assert not rule_met({"a": {"auroc": {"B1_minus_V": GAIN}}, "b": {"auroc": {"B1_minus_V": 0.0}}})
