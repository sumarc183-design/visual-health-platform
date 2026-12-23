"""Étape 1 du plan d'adaptation de RETFound-Green, sur données fictives : mesure, règle, garde-fous."""

import sys

import numpy as np
import pandas as pd
import pytest
import torch

import scripts.green_etape1 as ge


def test_compare_gives_both_gaps_and_alerts():
    rng = np.random.default_rng(0)
    y = np.array([0] * 60 + [1] * 40)
    noise = rng.normal(size=100)
    p = {"V": y + noise, "K1": y + 0.5 * noise, "G": y + 0.2 * noise}
    out = ge.compare(y, p)
    assert out["images"] == 100 and out["with_dr"] == 40
    assert out["auroc"]["G_minus_V"] == pytest.approx(out["auroc"]["G"] - out["auroc"]["V"])
    assert out["auroc"]["G_minus_K1"] == pytest.approx(out["auroc"]["G"] - out["auroc"]["K1"])
    assert out["auroc"]["G_minus_V"] > 0
    assert set(out["at_sensitivity_0_90"]) == {"V", "K1", "G"}
    assert all(a["sensitivity"] >= 0.9 for a in out["at_sensitivity_0_90"].values())


def test_rule_is_the_mean_gain_over_bases():
    bases = {f"b{i}": {"auroc": {"G_minus_V": g, "G_minus_K1": 0.0}} for i, g in enumerate((0.05, 0.0, 0.01))}
    assert ge.mean_gap(bases, "G_minus_V") == pytest.approx(0.02)


def test_scores_cache_refuses_other_model(tmp_path, monkeypatch):
    monkeypatch.setattr(ge, "WORK", tmp_path)
    keys = np.array(["a", "b"])
    np.savez(tmp_path / "g_idrid.npz", keys=keys, p=np.array([0.1, 0.9]), fingerprint=np.array("ancien"))
    with pytest.raises(ValueError, match="ne correspond pas"):
        ge.cached_scores("idrid", "g", "nouveau", None, keys, pd.Series(["x", "y"]))
    assert ge.cached_scores("idrid", "g", "ancien", None, keys, pd.Series(["x", "y"])).tolist() == [0.1, 0.9]


def test_refuses_g_trained_with_another_configuration(tmp_path):
    torch.save({"state_dict": {}, "backbone": "green", "image_size": 224}, tmp_path / "g_green_adapte.pt")
    with pytest.raises(ValueError, match="autre configuration"):
        ge.load_g(tmp_path)


def test_single_run(tmp_path, monkeypatch):
    result = tmp_path / "green_etape1.json"
    result.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(ge, "RESULT", result)
    monkeypatch.setattr(sys, "argv", ["green_etape1.py", "--g-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="passage unique"):
        ge.main()
