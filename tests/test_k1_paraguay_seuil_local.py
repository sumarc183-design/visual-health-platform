"""Seuil recalé sur place au Paraguay, sur données fictives : moitiés, seuils, courbe, passage unique."""

import sys

import numpy as np
import pytest

import scripts.k1_paraguay_seuil_local as sl


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    grade = rng.choice([0, 0, 1, 2, 3, 4], size=n)
    sick = grade >= 1
    noise = rng.normal(size=n)
    return grade, sick, {"V": sick + 1.0 * noise, "K1": sick + 0.4 * noise}


def test_halves_are_disjoint_and_stratified():
    grade, _, _ = _data()
    tune, test = sl.halves(grade)
    assert not (tune & test).any() and (tune | test).all()
    for g in range(5):
        assert abs((grade[tune] == g).sum() - (grade[test] == g).sum()) <= 1
    assert (sl.halves(grade)[0] == tune).all()  # graine fixe


def test_local_thresholds_reach_the_target_on_the_tuning_half():
    grade, sick, p = _data()
    tune, _ = sl.halves(grade)
    t = sl.local_thresholds(sick, p, tune)
    for k, v in p.items():
        assert np.mean(v[tune][sick[tune]] >= t[k]) >= sl.TARGET


def test_sample_size_curve(monkeypatch):
    monkeypatch.setattr(sl, "DRAWS", 10)
    monkeypatch.setattr(sl, "SAMPLE_SIZES", (50,))
    grade, sick, p = _data()
    tune, test = sl.halves(grade)
    out = sl.sample_size_curve(sick, p, tune, test)
    assert set(out["50"]) == {"V", "K1"}
    assert out["50"]["K1"]["median_false_alerts_per_100"] < out["50"]["V"]["median_false_alerts_per_100"]
    assert out == sl.sample_size_curve(sick, p, tune, test)


def test_single_run(tmp_path, monkeypatch):
    result = tmp_path / "k1_paraguay_seuil_local.json"
    result.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sl, "RESULT", result)
    monkeypatch.setattr(sys, "argv", ["k1_paraguay_seuil_local.py"])
    with pytest.raises(SystemExit, match="passage unique"):
        sl.main()
