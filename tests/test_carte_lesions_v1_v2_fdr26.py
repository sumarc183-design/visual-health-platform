import numpy as np
import pytest

from scripts.carte_lesions_v1_v2_fdr26 import decision, detection, floor_of


@pytest.mark.parametrize(
    ("ci", "expected"),
    [
        ([0.01, 0.05], "la v2 reste servie"),
        ([-0.01, 0.05], "choix à soumettre"),
        ([0.0, 0.05], "choix à soumettre"),
        ([-0.05, 0.0], "choix à soumettre"),
        ([-0.05, -0.01], "retour à la v1"),
    ],
)
def test_decision_follows_the_plan(ci, expected):
    assert expected in decision(ci)


def test_difference_is_v2_minus_v1_and_ignores_other_grades():
    grade = np.array([0] * 20 + [2] * 20 + [1] * 5)
    groups = np.array([f"p{i}" for i in range(45)])
    v1 = np.r_[np.tile([0.2, 0.6], 20), np.full(5, 0.9)]
    v2 = np.r_[np.full(20, 0.1), np.full(20, 0.9), np.full(5, 0.0)]
    out = detection(grade >= 2, grade, v1, v2, groups)
    assert (out["n_pos"], out["n_neg"], out["patients"]) == (20, 20, 40)
    assert out["v1"]["auroc"] == 0.5
    assert out["v2"]["auroc"] == 1.0
    assert out["v2_minus_v1"]["diff"] == 0.5
    assert out["v2_minus_v1"]["ci"][0] > 0


def test_floor_is_the_95th_percentile():
    assert floor_of(np.arange(101)) == 95.0
