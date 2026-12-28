"""Comparaison aux systèmes commerciaux : règles par patient et critère « à adresser » (données fictives)."""

import numpy as np
import pandas as pd
import pytest

from scripts import brset
from scripts import comparaison_existant as ce


@pytest.fixture(autouse=True)
def few_draws(monkeypatch):
    monkeypatch.setattr(brset, "N_BOOT", 50)


def test_rules_a_and_b_per_patient():
    table = pd.DataFrame(
        {
            "group": ["p1", "p1", "p1", "p2"],
            "eye": ["G", "G", "D", "G"],
            "p": [0.9, 0.1, 0.3, 0.2],
            "grade": [2, 2, 0, 1],
        }
    )
    people = ce.patients(table)
    assert people.loc["p1", "score_any"] == 0.9 and people.loc["p1", "score_eyes"] == 0.5
    assert people.loc["p1", "grade"] == 2 and people.loc["p2", "grade"] == 1


def test_without_eye_each_image_counts_alone():
    table = pd.DataFrame({"group": ["p1", "p1"], "eye": [None, None], "p": [0.2, 0.8], "grade": [0, 3]})
    people = ce.patients(table)
    assert people.loc["p1", "score_any"] == 0.8 and people.loc["p1", "score_eyes"] == 0.8


def test_stage_one_is_negative_for_referral_but_not_for_any_retinopathy():
    grade = np.array([0, 1, 2, 3])
    decided = np.array([False, True, True, False])
    m = ce.measure(grade, decided)
    assert m["sensitivity_referable"] == 0.5
    assert m["specificity_not_referable"] == 0.5 and m["specificity_no_retinopathy"] == 1.0
    assert m["referred_per_100"] == 50.0


def test_evaluate_gives_point_and_interval():
    rng = np.random.default_rng(0)
    people = pd.DataFrame({"score_any": rng.random(40), "score_eyes": rng.random(40), "grade": rng.integers(0, 4, 40)})
    out = ce.evaluate(people, {"A": ("score_any", 0.5)})
    a = out["A"]["sensitivity_referable"]
    assert a["ci95"][0] <= a["value"] <= a["ci95"][1] and out["patients"]["all"] == 40


def test_eyes_are_resampled_with_their_patient():
    table = pd.DataFrame(
        {
            "group": ["p1", "p1", "p2", "p2", "p3"],
            "eye": ["G", "D", "G", "D", "G"],
            "p": [0.9, 0.1, 0.2, 0.8, 0.05],
            "grade": [2, 0, 1, 3, 0],
        }
    )
    eyes = ce.eyes_of(table)
    out = ce.evaluate_eyes(eyes, 0.5)
    assert out["eyes"] == {"all": 5, "referable": 2, "not_referable": 3, "without_retinopathy": 2}
    assert out["sensitivity_referable"]["value"] == 1.0 and out["specificity_not_referable"]["value"] == 1.0


def test_an_archive_that_does_not_give_back_the_published_figures_is_refused(tmp_path, monkeypatch):
    check = tmp_path / "publie.json"
    check.write_text(
        '{"threshold": 0.5, "bases": {"x": {"all_images": {"images": 4, "sensitivity": 0.5, "specificity": 1.0}}}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(ce, "CHECK", check)
    archive = tmp_path / "x.npz"
    np.savez(archive, p_dr_screening=np.array([0.9, 0.1, 0.2, 0.3]), grade=np.array([2, 1, 0, 0]))
    assert len(ce.check_snapshot(archive, "x", 0.5)) == 16
    with pytest.raises(ValueError, match="seuil"):
        ce.check_snapshot(archive, "x", 0.4)
    np.savez(archive, p_dr_screening=np.array([0.9, 0.9, 0.2, 0.3]), grade=np.array([2, 1, 0, 0]))
    with pytest.raises(ValueError, match="publiés"):
        ce.check_snapshot(archive, "x", 0.5)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_no_events_have_no_estimate_or_interval():
    people = pd.DataFrame({"score_any": [0.1, 0.3], "grade": [0, 0]})
    out = ce.evaluate(people, {"A": ("score_any", 0.5)})["A"]
    assert out["sensitivity_referable"] == {"value": None, "ci95": None, "valid_draws": 0}
    assert out["specificity_no_retinopathy"]["valid_draws"] == 50
