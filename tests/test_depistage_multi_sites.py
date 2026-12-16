"""Dépistage multi-sites : site laissé de côté, équilibrage, seuil commun et critères."""

import numpy as np
import pytest

from scripts import depistage_multi_sites as ms

NAMES = ("rfmid", "eyepacs", *ms.COUNTED, *ms.REPORTED)


@pytest.fixture
def sites():
    rng = np.random.default_rng(0)
    out = {}
    for name in NAMES:
        grade = rng.integers(0, 5, 200) * (rng.random(200) < 0.6)
        X = rng.normal(0, 1, (200, 16)).astype(np.float32)
        X[:, 0] += 2.0 * (grade >= 1)
        out[name] = ms.make_site(X, grade, [f"p{i // 2}" for i in range(200)])
    return out


def test_validation_never_shares_a_group_with_training(sites):
    for site in sites.values():
        assert not set(site.groups[site.fit]) & set(site.groups[site.val])
        assert len(site.fit) + len(site.val) == 200


def test_balanced_training_gives_each_base_and_class_the_same_weight(monkeypatch):
    monkeypatch.setattr(ms, "CELL", 30)
    parts = [
        (np.zeros((100, 2)), np.r_[np.ones(10), np.zeros(90)]),
        (np.ones((80, 2)), np.r_[np.ones(60), np.zeros(20)]),
    ]
    X, y = ms.training_set(parts, "equilibrees")
    assert len(y) == 120 and y.mean() == 0.5 and X[:, 0].mean() == 0.5
    assert len(ms.training_set(parts, "reunies")[1]) == 180
    with pytest.raises(ValueError):
        ms.training_set(parts, "autre")


def test_shared_threshold_weights_bases_equally():
    big = (np.ones(1000), np.linspace(0.5, 1, 1000))
    small = (np.ones(10), np.linspace(0.0, 0.1, 10))
    t = ms.shared_threshold([big, small])
    reached = lambda v: np.mean([(p >= v).mean() for _, p in (big, small)])  # noqa: E731
    assert reached(t) >= 0.90 and reached(np.nextafter(t, 1)) < 0.90
    assert t < 0.1  # la petite base n'est pas noyée par la grande


def test_specificity_at_target():
    y = np.r_[np.ones(10), np.zeros(4)]
    p = np.r_[np.arange(10) / 10 + 0.05, [0.0, 0.1, 0.2, 0.9]]
    assert ms.specificity_at_target(y, p) == 0.5  # seuil 0,15 : 9 malades sur 10, deux sains en dessous


def test_held_out_site_and_its_duplicates_are_not_used(sites, monkeypatch):
    sites["eyepacs"].X[sites["eyepacs"].fit[0]] = sites["idrid"].X[0]
    seen = {}

    def fake_fit(X, y, seed):
        seen["X"] = X
        return None

    monkeypatch.setattr(ms, "fit_head", fake_fit)
    monkeypatch.setattr(ms, "sigmoid_scores", lambda head, X: X[:, :1])
    _, _, removed = ms.leave_site_out(sites, "idrid", "reunies")
    assert "idrid" not in removed and removed["eyepacs"] == 1
    held = {row.tobytes() for row in sites["idrid"].X}
    assert not held & {row.tobytes() for row in seen["X"]}


def test_criteria_compare_with_the_served_head(sites, monkeypatch):
    monkeypatch.setattr(ms, "N_BOOT", 50)
    rng = np.random.default_rng(1)
    evaluated = (*ms.COUNTED, *ms.REPORTED)
    bad = {n: rng.random(200) for n in evaluated}
    good = {n: sites[n].y * 0.5 + rng.random(200) * 0.4 for n in evaluated}
    better = ms.evaluate_variant(sites, {n: (good[n], 0.5) for n in evaluated}, bad, 0.5)
    assert better["all_met"] and better["mean_auroc_gain"]["diff"] > 0.3
    worse = ms.evaluate_variant(sites, {n: (bad[n], 0.5) for n in evaluated}, good, 0.5)
    assert not any(worse["criteria"].values())
    same = ms.evaluate_variant(sites, {n: (good[n], 0.5) for n in evaluated}, good, 0.5)
    assert same["mean_auroc_gain"]["diff"] == 0 and not same["criteria"]["A_mean_auroc_gain"]


def test_analysis_runs_end_to_end(sites, monkeypatch):
    monkeypatch.setattr(ms, "N_BOOT", 20)
    monkeypatch.setattr(ms, "CELL", 50)
    served = {n: sites[n].X[:, 1] for n in (*ms.COUNTED, *ms.REPORTED)}
    report = ms.analyse(sites, served, 0.0)
    assert report["chosen"] in ms.VARIANTS
    assert set(report["variants"]["reunies"]["by_site"]) == {*ms.COUNTED, *ms.REPORTED}
