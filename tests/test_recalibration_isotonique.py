"""Recalage isotonique sur données synthétiques mal calibrées."""

import numpy as np

from scripts.recalibration_isotonique import evaluate, isotonic


def _site(n=600, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    p = 1 / (1 + np.exp(-(3 * z + 1.5)))
    return y, p, np.array([f"i{k}" for k in range(n)])


def test_isotonic_is_monotone_and_bounded():
    y, p, _ = _site()
    q = isotonic(y, p).predict(np.sort(p))
    assert np.all(np.diff(q) >= 0) and q.min() >= 0 and q.max() <= 1


def test_evaluate_reports_both_methods_and_flags():
    y, p, groups = _site()
    out = evaluate(y, p, groups, threshold=0.5)
    assert out["isotonic"]["ece_after"] < out["ece_before"]
    assert "ece_after" in out["platt_comparison"]
    assert isinstance(out["criterion_met"], bool) and isinstance(out["descriptive_only"], bool)
    assert out["isotonic"]["decisions_changed"] >= 0
