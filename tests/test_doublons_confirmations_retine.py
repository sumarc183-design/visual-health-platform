"""Contrôle des doublons entre bases de confirmation et apprentissage des têtes."""

import numpy as np

from scripts.doublons_confirmations_retine import compare


def _base(n=60):
    rng = np.random.default_rng(0)
    grade = np.arange(n) % 3
    scores = {k: (grade >= 1) * 0.4 + rng.random(n) * 0.6 for k in ("p_dr_screening", "p_retfound", "p_green")}
    return {"grade": grade, "groups": np.array([f"p{i}" for i in range(n)]), **scores}


def test_linked_images_are_removed_from_the_second_measure():
    z = _base()
    out = compare(z, np.array([1, 2, 3]), 0.5)
    assert out["linked_images"] == 3
    assert out["all_images"]["images"] == 60 and out["without_linked"]["images"] == 57
    assert out["without_linked"]["dr"] == out["all_images"]["dr"] - 2


def test_without_duplicates_nothing_is_recomputed():
    assert "without_linked" not in compare(_base(), np.array([], dtype=int), 0.5)
