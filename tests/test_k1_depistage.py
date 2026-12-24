"""Plan K1 comme dépistage, sur données fictives : décisions à seuil fixe, critères, garde-fous."""

import sys

import numpy as np
import pytest

import scripts.k1_depistage as kd


def test_decisions_per_100():
    sick = np.array([True, True, False, False, False])
    decided = np.array([True, False, True, False, False])
    d = kd.decisions(sick, decided)
    assert d["sensitivity"] == 0.5 and d["specificity"] == pytest.approx(2 / 3)
    assert d["false_alerts_per_100"] == pytest.approx(20) and d["missed_per_100"] == pytest.approx(20)


def _data(n=500, seed=0):
    rng = np.random.default_rng(seed)
    sick = rng.random(n) < 0.4
    noise = rng.normal(size=n)
    return sick, {"V": sick + 1.5 * noise, "K1": sick + 0.4 * noise}


def test_fixed_thresholds_and_paired_bootstrap(monkeypatch):
    monkeypatch.setattr(kd, "N_BOOT", 50)
    sick, p = _data()
    thresholds = {"V": -1.0, "K1": 0.0}
    point = kd.measure(sick, p, thresholds)
    assert point["false_alerts_per_100_K1_minus_V"] == pytest.approx(
        point["false_alerts_per_100_K1"] - point["false_alerts_per_100_V"]
    )
    res = kd.base_result(sick, p, thresholds, "image")
    assert res["n"] == 500 and res["unit"] == "image"
    assert res["false_alerts_reduced"] and res["use_condition_met"]
    assert res["ci95_paired_bootstrap"] == kd.paired_bootstrap(sick, p, thresholds)  # graine fixe


def test_verdict_follows_the_plan_table():
    ok = {"use_condition_met": True, "false_alerts_reduced": True}
    assert kd.verdict({"a": ok, "b": ok})["consequence"].startswith("proposer K1")
    weak = {**ok, "use_condition_met": False}
    assert kd.verdict({"a": ok, "b": weak})["consequence"] == "K1 seulement avec un seuil adapté au site"
    none = {**ok, "false_alerts_reduced": False}
    assert kd.verdict({"a": ok, "b": none})["consequence"] == "V reste servi"


def test_stored_scores_refuse_other_k1_or_images(tmp_path):
    path = tmp_path / "k1.npz"
    np.savez(path, keys=np.array(["a", "b"], dtype=object), p=np.array([0.1, 0.9]), fingerprint=np.array("autre"))
    with pytest.raises(ValueError, match="autre K1"):
        kd.stored_scores(path, np.array(["a", "b"]), "fingerprint")
    np.savez(path, keys=np.array(["a", "b"]), p=np.array([0.1, 0.9]), fingerprint=np.array(kd.K1_FINGERPRINT))
    with pytest.raises(ValueError, match="images différentes"):
        kd.stored_scores(path, np.array(["a", "c"]), "fingerprint")
    assert kd.stored_scores(path, np.array(["a", "b"]), "fingerprint").tolist() == [0.1, 0.9]


def test_single_run(tmp_path, monkeypatch):
    result = tmp_path / "k1_depistage.json"
    result.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(kd, "RESULT", result)
    monkeypatch.setattr(sys, "argv", ["k1_depistage.py"])
    with pytest.raises(SystemExit, match="passage unique"):
        kd.main()
