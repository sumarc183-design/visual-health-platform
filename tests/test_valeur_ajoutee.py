"""Comparaison à un modèle classique : choix du réglage, tirages et verdict (données synthétiques)."""

import numpy as np
import pandas as pd
import pytest

from scripts import brset
from scripts import valeur_ajoutee as va


@pytest.fixture(autouse=True)
def few_draws(monkeypatch):
    monkeypatch.setattr(brset, "N_BOOT", 100)


def noisy(sick, strength, seed, rows=1):
    rng = np.random.default_rng(seed)
    return strength * sick + rng.normal(size=(rows, len(sick)))


def test_first_photo_of_each_eye():
    table = pd.DataFrame({"key": ["a_l2", "a_l1", "a_r1"], "group": "a", "eye": ["l", "l", "r"]})
    assert list(va.one_photo_per_eye(table)["key"]) == ["a_l1", "a_r1"]


def test_both_eyes_of_drawn_patients_are_taken():
    groups = np.repeat(np.arange(50), 2)
    rows = va.draw_patients(groups, 10, 3)
    assert len(rows) == 20 and len(np.unique(groups[rows])) == 10
    assert np.array_equal(rows, va.draw_patients(groups, 10, 3))
    assert not np.array_equal(rows, va.draw_patients(groups, 10, 4))
    assert len(va.draw_patients(groups, None, 0)) == 100


def test_best_setting_gives_the_same_weight_to_each_base():
    runs = [
        {"base": "a", "draw": 0, "lr": 1e-4, "epochs": 5, "auroc": 0.9},
        {"base": "a", "draw": 1, "lr": 1e-4, "epochs": 5, "auroc": 0.9},
        {"base": "b", "draw": 0, "lr": 1e-4, "epochs": 5, "auroc": 0.5},
        {"base": "a", "draw": 0, "lr": 3e-5, "epochs": 15, "auroc": 0.75},
        {"base": "b", "draw": 0, "lr": 3e-5, "epochs": 15, "auroc": 0.75},
    ]
    best = va.best_setting(runs)
    assert (best["lr"], best["epochs"]) == (3e-5, 15)


def test_superiority_needs_the_three_comparisons():
    sick = np.arange(400) % 3 == 0
    weak = {"K1": noisy(sick, 0.5, 1), "K2_100": noisy(sick, 0.5, 2, rows=3), "K3": noisy(sick, 0.5, 3)}
    result = va.compare(sick, {"V": noisy(sick, 3, 0), **weak})
    assert va.verdict(result)["superiority"]
    assert result["V_minus_K1"]["value"] == pytest.approx(result["V"]["value"] - result["K1"]["value"])
    strong = {**weak, "K3": noisy(sick, 3, 4)}
    outcome = va.verdict(va.compare(sick, {"V": noisy(sick, 3, 0), **strong}))
    assert not outcome["superiority"] and outcome["V_beats"]["K1"] and not outcome["V_beats"]["K3"]


def test_false_alerts_are_read_at_the_same_sensitivity():
    sick = np.arange(1000) % 4 == 0
    good, bad = (va.alerts_at_equal_sensitivity(sick, noisy(sick, s, 0)) for s in (3, 1))
    assert good["missed_per_100"] == bad["missed_per_100"] == pytest.approx(2.5, abs=0.2)
    assert good["false_alerts_per_100"] < bad["false_alerts_per_100"]


def test_grid_and_draws_are_those_of_the_plan():
    assert va.RATES == (3e-5, 1e-4, 3e-4) and va.EPOCHS == (5, 15)
    assert len(va.k2_runs()) == 31 and va.REFERENCE_SIZE == 100
