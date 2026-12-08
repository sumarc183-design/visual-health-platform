"""Adaptation croisée du seuil glaucome, sur des scores synthétiques décalés vers le bas."""

import numpy as np
import pytest

from scripts.adaptation_papila import analyse, check_reproduction, split_patients


def _site(seed=0, patients=210):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"p{i}" for i in range(patients)], 2)
    y = np.repeat((rng.random(patients) < 0.25).astype(int), 2)
    p = np.clip(0.02 + 0.06 * y + rng.normal(0, 0.015, len(y)), 0, 1)  # scores bas sur ce site
    return y, p, groups


def test_split_keeps_each_patient_on_one_side():
    y, _, groups = _site()
    in_a = split_patients(y, groups)
    assert not set(groups[in_a]) & set(groups[~in_a])
    assert abs(int(y[in_a].sum()) - int(y[~in_a].sum())) <= 2


def test_each_half_is_judged_by_the_threshold_of_the_other():
    y, p, groups = _site()
    in_a = split_patients(y, groups)
    p = np.where(in_a, p + 0.5, p)  # la moitié A a des scores bien plus hauts que B
    out = analyse(y, p, groups, frozen_threshold=0.9)
    # Seuil de B appliqué à A : tout est positif ; seuil de A appliqué à B : tout est négatif.
    assert out["at_adapted_threshold"]["sensitivity"] == pytest.approx(y[in_a].sum() / y.sum())
    assert out["at_adapted_threshold"]["specificity"] == pytest.approx((y[~in_a] == 0).sum() / (y == 0).sum())


def test_adapted_threshold_recovers_sensitivity_lost_by_the_frozen_one():
    y, p, groups = _site()
    out = analyse(y, p, groups, frozen_threshold=0.15)
    assert out["at_frozen_threshold"]["sensitivity"] < 0.1
    assert out["at_adapted_threshold"]["sensitivity"] >= 0.8
    assert set(out["sample_size_curve"]) == {"25", "50", "100"}


def test_a_different_measure_stops_the_run():
    published = dict(n_eyes=420, n_glaucoma=87, n_patients=210, auroc=0.828, sensitivity=0.287, specificity=0.991)
    check_reproduction(dict(published), published)
    with pytest.raises(SystemExit):
        check_reproduction({**published, "auroc": 0.83}, published)
