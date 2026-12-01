"""Tête photo multi-sources : tours en laissant une source de côté, sur données synthétiques."""

import numpy as np

from scripts.tete_photo_multisources import criterion_met, one_round


def _source(name, n, shift, rng, tone=False):
    y = rng.integers(0, 2, n)
    X = (rng.normal(size=(n, 12)) + np.outer(y, np.ones(12)) * 0.8 + shift).astype(np.float32)
    s = {"X": X, "y": y, "groups": [f"{name}/{i // 2}" for i in range(n)]}
    if tone:
        s["tone"] = np.array(["I-II", "III-IV", "V-VI"])[np.arange(n) % 3]
    return s


def test_criterion():
    assert criterion_met({"auroc": 0.72, "ci": [0.61, 0.8]})
    assert not criterion_met({"auroc": 0.72, "ci": [0.59, 0.8]})
    assert not criterion_met({"auroc": 0.69, "ci": [0.65, 0.75]})


def test_round_keeps_held_out_source_unseen_and_removes_linked():
    rng = np.random.default_rng(0)
    src = {
        "a": _source("a", 300, 0.0, rng),
        "b": _source("b", 300, 0.5, rng),
        "c": _source("c", 240, -0.5, rng, tone=True),
    }
    src["c"]["X"][0] = src["a"]["X"][0]  # image de test identique à une image d'apprentissage
    out = one_round(src, "c")
    assert out["train_sources"] == ["a", "b"]
    assert out["test_removed_linked_to_train"] == 1
    assert out["test"]["images"] == 239
    assert sum(out["train_images"].values()) == 600
    assert set(out["by_tone"]) == {"I-II", "III-IV", "V-VI"}
    assert out["test"]["auroc"] > 0.6
