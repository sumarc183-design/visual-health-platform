"""Performances par sous-groupe, sur données synthétiques."""

import numpy as np
import pandas as pd

import scripts.subgroup_performance as sg


def test_groups_follow_the_plan_bounds_and_keep_missing_values():
    age = pd.Series([40, 41, 60, 61, np.nan])
    assert list(sg.age_groups(age, (40, 60))) == ["≤ 40 ans", "41 à 60 ans", "41 à 60 ans", "> 60 ans", "âge manquant"]
    assert list(sg.sex_groups(pd.Series(["male", "female", None]))) == ["homme", "femme", "sexe manquant"]
    tone = sg.tone_groups(pd.Series([0, 2, 3, 4, 5, np.nan]))
    dark, light = "teint 0-2 (plus foncé)", "teint 4-5 (plus clair)"
    assert list(tone) == [dark, dark, "teint 3", light, light, "teint manquant"]


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros((n, 2), int)
    y[np.arange(n), rng.integers(0, 2, n)] = 1
    group = pd.Series(np.where(np.arange(n) < n // 3, "a", "b"))
    noise = np.where(group == "a", 2.0, 0.3)[:, None]  # groupe « a » beaucoup moins bien classé
    p = y + rng.normal(0, 1, y.shape) * noise
    return y, p, group


def test_degraded_group_is_flagged_and_its_rest_is_better():
    y, p, group = _data()
    clusters = np.arange(len(y)).astype(str)
    out = sg.measure(y, p, group, clusters, ["MEL", "NV"], mel=True)
    a = out["a"]["auroc_melanoma"]
    assert a["group"] < a["rest"] and a["ci95"][1] < 0 and a["flagged"]
    assert out["b"]["auroc_macro"]["diff"] > 0
    assert out["a"]["auroc_macro"]["classes"] == ["MEL", "NV"]


def test_small_group_is_reported_as_insufficient():
    y, p, _ = _data()
    group = pd.Series(np.where(np.arange(len(y)) < 20, "petit", "grand"))
    out = sg.measure(y, p, group, np.arange(len(y)).astype(str), ["MEL", "NV"], mel=True)
    assert out["petit"]["auroc_melanoma"] == "effectif insuffisant"
    assert out["petit"]["auroc_macro"] == "effectif insuffisant"
