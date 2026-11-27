"""Contrôle de bout en bout du socle : comparaison aux scores archivés (données synthétiques)."""

import numpy as np

import scripts.socle_check as sc


def _pred(probs: dict, threshold: float = 0.5, rejected: bool = False) -> dict:
    findings = {
        k: {"probability": p, "threshold": threshold, "decision": "positif" if p >= threshold else "négatif"}
        for k, p in probs.items()
    }
    return {"rejected": rejected, "findings": findings}


def test_sample_is_reproducible_and_without_replacement():
    a, b = sc.sample(100), sc.sample(100)
    assert (a == b).all() and len(set(a)) == sc.N_IMAGES


def test_identical_scores_meet_the_criterion():
    archived = np.array([[0.2, 0.7], [0.9, 0.1]])
    preds = [_pred({"A": 0.2 + 1e-7, "B": 0.7}), _pred({"A": 0.9, "B": 0.1})]
    out = sc.compare(archived, preds, ["A", "B"])
    assert out["met"] and out["scores_compared"] == 4 and out["max_abs_gap"] < 1e-6


def test_gap_decision_flip_or_rejection_fail_the_criterion():
    archived = np.array([[0.4999999]])
    flipped = sc.compare(archived, [_pred({"A": 0.5000001})], ["A"])  # écart minuscule, décision changée
    assert flipped["decision_disagreements"] == 1 and not flipped["met"]
    assert not sc.compare(np.array([[0.2]]), [_pred({"A": 0.3})], ["A"])["met"]
    assert not sc.compare(np.array([[0.2]]), [_pred({"A": 0.2}, rejected=True)], ["A"])["met"]
