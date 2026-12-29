"""Calibration propre à K1 (plan docs/plans/k1_calibration.md) : contrôles sur données synthétiques,
sans lire aucune base ni aucun score de K1."""

import numpy as np
import pytest

from scripts import k1_calibration as kc
from scripts.recalibration_site import Platt


@pytest.fixture(autouse=True)
def fewer_draws(monkeypatch):
    monkeypatch.setattr(kc, "N_BOOT", 200)


def synthetic(n=2000, seed=0, squash=1.0):
    """Scores calibrés (squash=1) ou écrasés vers 0 sur l'échelle logit (comme un seuil servi très bas)."""
    rng = np.random.default_rng(seed)
    true = rng.uniform(0.02, 0.98, n)
    y = (rng.uniform(size=n) < true).astype(int)
    if squash == 1:
        return y, true
    logit = np.log(true / (1 - true))
    return y, 1 / (1 + np.exp(-(squash * logit - 3)))  # déformation que Platt sait défaire


def test_draws_keep_whole_units():
    groups = np.array(["a", "a", "b", "c", "c", "c"])
    for i in list(kc.draws(groups))[:20]:
        drawn = groups[i]
        for g in set(drawn):
            assert (drawn == g).sum() % (groups == g).sum() == 0


def test_calibrated_scores_meet_q1_and_squashed_do_not():
    y, p = synthetic()
    keys = np.arange(len(y)).astype(str)
    good = kc.Base(y, p, keys, "image", kc.halves(y, 42))
    out = kc.evaluate(good, Platt(y, p))
    assert out["q1_raw"]["met"] is True
    y2, p2 = synthetic(squash=0.5)
    bad = kc.Base(y2, p2, keys, "image", kc.halves(y2, 42))
    out = kc.evaluate(bad, Platt(y, p))
    assert out["q1_raw"]["met"] is False
    assert out["q3_local"]["met"] is True and out["q3_local"]["after_minus_before"]["diff"] < 0


def test_small_test_half_gives_no_verdict_and_missing_halves_skip_q3():
    y, p = synthetic(n=150)
    keys = np.arange(len(y)).astype(str)
    out = kc.evaluate(kc.Base(y, p, keys, "image", kc.halves(y, 42)), Platt(y, p))
    assert out["q3_local"]["met"] is None
    out = kc.evaluate(kc.Base(y, p, keys, "patient"), Platt(y, p))
    assert "skipped" in out["q3_local"]


def test_base_rejects_out_of_range_scores():
    with pytest.raises(ValueError):
        kc.Base([0, 1], [0.2, 1.2], ["a", "b"], "image")
