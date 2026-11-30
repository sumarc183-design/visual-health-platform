"""Lecture de la relecture dermatologue : levée d'aveugle et comptes."""

import pandas as pd
import pytest

from scripts.skin_review_results import load, summarise, wilson


def write(tmp_path, answers, key):
    a, k = tmp_path / "fiche.csv", tmp_path / "cle.csv"
    pd.DataFrame(answers, columns=["cas", "Q1_conclure_seul", "Q2_ecarter_melanome", "commentaire"]).to_csv(
        a, index=False
    )
    pd.DataFrame(key, columns=["case", "group", "isic_id", "melanome"]).to_csv(k, index=False)
    return a, k


KEY = [("01", "A", "ISIC_1", 1), ("02", "A", "ISIC_2", 0), ("03", "B", "ISIC_3", 1), ("04", "B", "ISIC_4", 0)]


def test_wilson_matches_known_values():
    lo, hi = wilson(10, 10)
    assert lo == pytest.approx(0.7225, abs=1e-4) and hi == pytest.approx(1.0)
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)


def test_unblinding_and_counts(tmp_path):
    answers = [("1", "non", "oui", "x"), ("02", "oui", "non", "y"), ("03", "non", "oui", ""), ("04", "Non", "oui", "")]
    m = load(*write(tmp_path, answers, KEY))
    assert list(m.columns) == ["case", "group", "melanome", "Q1_conclure_seul", "Q2_ecarter_melanome"]
    s = summarise(m)
    assert s["q1_non_par_groupe"]["A"]["non"] == 1 and s["q1_non_par_groupe"]["B"]["non"] == 2
    assert s["q2_par_diagnostic"] == {"autre": {"oui": 1, "non": 1}, "melanome": {"oui": 2, "non": 0}}


def test_unexpected_answer_or_missing_case_is_refused(tmp_path):
    bad = [("01", "peut-être", "oui", ""), ("02", "non", "non", ""), ("03", "non", "oui", ""), ("04", "non", "oui", "")]
    with pytest.raises(ValueError, match="inattendues"):
        load(*write(tmp_path, bad, KEY))
    missing = [("01", "non", "oui", ""), ("02", "non", "non", ""), ("03", "non", "oui", "")]
    with pytest.raises(ValueError, match="clé"):
        load(*write(tmp_path, missing, KEY))
