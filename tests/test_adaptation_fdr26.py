"""Adaptation du seuil à un site, sur des scores synthétiques décalés vers le bas."""

import numpy as np

from scripts.adaptation_fdr26 import analyse, split_patients


def _site(seed=0, patients=600):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"p{i}" for i in range(patients)], 2)
    grade = np.repeat(rng.integers(0, 5, patients), 2)
    y = (grade >= 1).astype(np.float32)
    p = np.clip(0.05 + 0.25 * y + rng.normal(0, 0.08, len(y)), 0, 1)  # scores bas sur ce site
    return y, grade, groups, p


def test_split_keeps_each_patient_on_one_side():
    y, grade, groups, _ = _site()
    tune, test = split_patients(groups, grade)
    assert not set(groups[tune]) & set(groups[test])
    assert abs(tune.sum() - test.sum()) <= 2


def test_adapted_threshold_recovers_sensitivity_lost_by_the_served_one():
    y, grade, groups, p = _site()
    out = analyse(y, grade, groups, p, served_threshold=0.40)
    assert out["test_at_served_threshold"]["sensitivity"] < 0.5
    assert out["test_at_adapted_threshold"]["sensitivity"] >= 0.85
    assert out["criterion_met"]
    assert set(out["sample_size_curve"]) == {"50", "100", "200", "400"}
