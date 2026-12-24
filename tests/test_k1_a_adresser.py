"""K1 sur le critère « à adresser », sur données fictives : mesures, seuils, règle patient, garde-fous."""

import sys

import numpy as np
import pandas as pd
import pytest

import scripts.k1_a_adresser as ka


def test_measure_uses_stage_2_and_both_specificities():
    grade = np.array([0, 0, 1, 1, 2, 3])
    decided = np.array([False, True, True, False, True, False])
    m = ka.measure(grade, decided)
    assert m["sensitivity_referable"] == 0.5
    assert m["specificity_not_referable"] == 0.5  # stades 0 et 1 : 2 sur 4 non adressés
    assert m["specificity_without_dr"] == 0.5
    assert m["referred_per_100"] == pytest.approx(50)
    assert ka.denominators(grade) == {"all": 6, "referable": 2, "not_referable": 4, "without_dr": 2}


def test_thresholds_check_the_served_one():
    rng = np.random.default_rng(0)
    grade = rng.integers(0, 5, 400)
    p = {"V": grade + rng.normal(size=400), "K1": grade + 0.3 * rng.normal(size=400)}
    a_v = float(ka.choose_threshold((grade >= 1).astype(int), p["V"], "sensitivity", ka.TARGET))
    out = ka.fixed_thresholds(grade, p, served_v=a_v)
    assert set(out) == {"A_any_dr", "B_referable"}
    assert out["B_referable"]["K1"] > out["A_any_dr"]["K1"]  # « à adresser » : seuil plus haut
    with pytest.raises(ValueError, match="seuil servi"):
        ka.fixed_thresholds(grade, p, served_v=a_v + 1)


def test_evaluate_is_paired_and_reads_the_published_level(monkeypatch):
    monkeypatch.setattr(ka, "N_BOOT", 30)
    rng = np.random.default_rng(1)
    grade = rng.integers(0, 5, 600)
    p = {"V": (grade >= 2) + 0.2 * rng.normal(size=600), "K1": (grade >= 2) + 0.05 * rng.normal(size=600)}
    out = ka.evaluate(grade, p, {"A_any_dr": {"V": 0.5, "K1": 0.5}})
    assert out["denominators"]["all"] == 600
    assert out["A_any_dr"]["K1"]["at_published_level"]
    assert out == ka.evaluate(grade, p, {"A_any_dr": {"V": 0.5, "K1": 0.5}})  # graine fixe


def test_jichi_patient_is_referred_if_one_image_is_above():
    part = pd.DataFrame({"group": ["a", "a", "b"], "grade": [0, 2, 1]})
    out = ka.jichi_patients(part, np.array([0.1, 0.7, 0.3]))
    assert out["p"].tolist() == [0.7, 0.3] and out["grade"].tolist() == [2, 1]


def test_single_run(tmp_path, monkeypatch):
    result = tmp_path / "k1_a_adresser.json"
    result.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(ka, "RESULT", result)
    monkeypatch.setattr(sys, "argv", ["k1_a_adresser.py"])
    with pytest.raises(SystemExit, match="passage unique"):
        ka.main()
