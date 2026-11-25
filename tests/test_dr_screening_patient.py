"""Règles d'agrégation du dépistage par patient, sur données synthétiques."""

import numpy as np
import pytest

from scripts.dr_screening_patient import (
    evaluate,
    eye_table,
    paired_bootstrap,
    patient_table,
    rates,
    rule_decisions,
)


def _patients():
    # patient 1 : œil gauche (0,2 ; 0,6), œil droit (0,1 ; 0,1), grades 0/1 puis 0/0
    # patient 2 : œil gauche (0,3 ; 0,3), œil droit (0,05 ; 0,05), tous grade 0
    patient = np.array(["1", "1", "1", "1", "2", "2", "2", "2"])
    eye = np.array(["l", "l", "r", "r", "l", "l", "r", "r"])
    p = np.array([0.2, 0.6, 0.1, 0.1, 0.3, 0.3, 0.05, 0.05])
    grade = np.array([0, 1, 0, 0, 0, 0, 0, 0])
    return patient_table(eye_table(patient, eye, p, grade))


def test_eye_and_patient_aggregation():
    patients = _patients()
    one, two = patients.iloc[0], patients.iloc[1]
    assert one["score_mean"] == pytest.approx(0.4)  # moyenne de l'œil gauche, max des yeux
    assert one["score_max"] == pytest.approx(0.6)
    assert one["grade"] == 1  # grade maximum des images, puis des yeux
    assert two["score_mean"] == pytest.approx(0.3)
    assert two["grade"] == 0
    assert list(patients["n_eyes"]) == [2, 2]


def test_rules_use_their_score_and_threshold():
    patients = _patients()
    d = rule_decisions(patients, threshold_a=0.25, threshold_b=0.5)
    assert list(d["A"]) == [True, True]  # max 0,6 et 0,3 >= 0,25
    assert list(d["B"]) == [False, False]  # moyennes 0,4 et 0,3 < 0,5
    assert list(d["C"]) == [True, False]  # max 0,6 >= 0,5 ; 0,3 < 0,5


def test_rates_and_evaluate():
    y = np.array([1, 1, 0, 0])
    assert rates(y, np.array([True, False, False, True])) == (0.5, 0.5)
    report = evaluate(_patients(), threshold_a=0.25, threshold_b=0.35, with_bootstrap=False)
    assert report["n_patients"] == 2 and report["n_positive"] == 1
    assert report["rules"]["B"]["sensitivity"] == 1.0 and report["rules"]["B"]["specificity"] == 1.0
    assert report["rules"]["A"]["specificity"] == 0.0
    assert report["spec_diff_B_minus_A"] == pytest.approx(1.0)


def test_paired_bootstrap_is_reproducible_and_paired():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    a = rng.random(200) < 0.5
    decisions = {"A": a, "B": a.copy(), "C": a}
    first = paired_bootstrap(y, decisions, n_boot=200)
    assert first == paired_bootstrap(y, decisions, n_boot=200)
    # mêmes décisions pour A et B : l'écart vaut 0 dans chaque tirage apparié
    assert first["spec_diff_B_minus_A"] == [0.0, 0.0]
