"""Constats F8, F9 et F10 (audit du 20 nov. 2026) sur src/eval/decision.py."""

import warnings

import numpy as np
import pytest

from scripts.decision_metrics import target_sensitivity
from src.eval.decision import apply_temperature, choose_threshold, expected_calibration_error, reliability_curve


def test_ece_is_invariant_to_permutation_with_ties():
    y = np.r_[np.zeros(500), np.ones(500)]
    p = np.full(1000, 0.5)
    assert expected_calibration_error(y, p) == pytest.approx(0.0)
    perm = np.random.default_rng(1).permutation(1000)
    assert expected_calibration_error(y[perm], p[perm]) == pytest.approx(0.0)
    assert reliability_curve(y, p) == [{"mean_probability": 0.5, "observed_rate": 0.5, "n": 1000}]


def test_ece_with_many_ties_and_unchanged_without_ties():
    rng = np.random.default_rng(0)
    p = rng.choice([0.1, 0.2, 0.7], size=600)
    y = (rng.random(600) < p).astype(float)
    ref = expected_calibration_error(y, p)
    for seed in range(3):
        perm = np.random.default_rng(seed).permutation(600)
        assert expected_calibration_error(y[perm], p[perm]) == pytest.approx(ref)
    q = rng.random(1000)
    z = (rng.random(1000) < q).astype(float)
    order = np.argsort(q)
    old = sum(len(c) * abs(z[c].mean() - q[c].mean()) for c in np.array_split(order, 10)) / 1000
    assert expected_calibration_error(z, q) == pytest.approx(old)


def test_temperature_is_float32_float64_consistent_on_saturated_scores():
    p = np.array([0.0, 1e-9, 0.3, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = apply_temperature(p.astype(np.float32), 10.0)
        b = apply_temperature(p, 10.0)
    assert np.isfinite(a).all() and np.allclose(a, b, atol=1e-6)
    assert a[-1] < 1.0 and a[0] > 0.0


@pytest.mark.parametrize("target", [1.1, float("nan"), float("inf"), -0.1, 0.0])
def test_invalid_target_sensitivity_is_refused(target):
    y, p = np.array([0, 1]), np.array([0.1, 0.9])
    with pytest.raises(ValueError):
        choose_threshold(y, p, "sensitivity", target)


def test_valid_targets_and_policies():
    y, p = np.array([0, 1]), np.array([0.1, 0.9])
    assert choose_threshold(y, p, "sensitivity", 1.0) == 0.9
    assert choose_threshold(y, p, "sensitivity", 0.9) == 0.9
    assert choose_threshold(y, p, "f1", float("nan")) == 0.9  # cible inutilisée en F1
    with pytest.raises(ValueError):
        choose_threshold(y, p, "autre")


def test_cli_rejects_invalid_target():
    import argparse

    assert target_sensitivity("0.9") == 0.9
    for text in ("1.1", "nan", "inf", "-0.1", "abc"):
        with pytest.raises(argparse.ArgumentTypeError):
            target_sensitivity(text)
