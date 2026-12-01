"""Recalage de Platt sur données synthétiques mal calibrées."""

import numpy as np

from scripts.recalibration_site import Platt, criterion_met, evaluate_base, split


def _site(n_patients=300, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"p{i}" for i in range(n_patients)], 4)
    z = rng.normal(size=len(groups))
    y = (rng.random(len(groups)) < 1 / (1 + np.exp(-z))).astype(int)
    p = 1 / (1 + np.exp(-(3 * z + 1.5)))  # trop confiant et décalé : mal calibré
    return y, p, groups


def test_split_by_patient():
    _, _, groups = _site()
    calib, evaluation = split(groups)
    assert not set(groups[calib]) & set(groups[evaluation])
    assert 0.25 < len(np.unique(groups[calib])) / 300 < 0.35


def test_platt_is_monotone_and_recovers_calibration():
    y, p, _ = _site(2000, 1)
    platt = Platt(y, p)
    q = platt(np.sort(p))
    assert np.all(np.diff(q) >= 0)
    assert abs(platt.a - 1 / 3) < 0.1


def test_evaluate_base_improves_ece_and_keeps_decisions():
    y, p, groups = _site()
    out = evaluate_base(y, p, groups, threshold=0.5)
    assert out["decisions_unchanged"]
    assert out["ece_after"] < out["ece_before"]
    assert set(out["calibration_size"]) == {"25", "50", "100"}
    assert isinstance(criterion_met(out), bool)
