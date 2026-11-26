"""Zone « à revoir » autour du seuil, sur données synthétiques."""

import numpy as np

import scripts.confidence_band as cb


def _data(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p = 1 / (1 + np.exp(-(2.0 * (y - 0.5) * 2 + rng.normal(0, 1.5, n))))
    return y, p


def test_width_puts_the_requested_share_of_validation_in_the_band():
    _, p = _data()
    widths = cb.band_widths(p, 0.5)
    for k, w in widths.items():
        assert abs((cb.distance(p, 0.5) < w).mean() - float(k)) < 0.01
    assert widths["0.05"] < widths["0.10"] < widths["0.20"]


def test_removing_borderline_cases_helps_when_errors_sit_near_the_threshold():
    y, p = _data()
    widths = cb.band_widths(p, 0.5)
    out = cb.evaluate(y, p, np.arange(len(y)), 0.5, widths["0.10"])
    assert out["spec_kept"] > out["spec_all"] and out["sens_kept"] > out["sens_all"]
    assert out["ci95"]["spec_diff"][0] > 0
    assert cb.criterion(out)["met"]
    assert out["positives_in_band"] + out["negatives_in_band"] == round(out["fraction_in_band"] * out["n"])


def test_band_not_transposable_when_test_share_is_out_of_range():
    y, p = _data()
    out = cb.evaluate(y, p, np.arange(len(y)), 0.5, 1e-6)  # bande presque vide
    assert out["fraction_in_band"] < cb.BAND_RANGE[0]
    assert not cb.criterion(out)["band_transposable"]


def test_bootstrap_resamples_whole_clusters():
    y, p = _data(400)
    clusters = np.repeat(np.arange(200), 2)
    out = cb.evaluate(y, p, clusters, 0.5, 0.5)
    assert out["bootstrap_skipped"] == 0
    lo, hi = out["ci95"]["fraction_in_band"]
    assert lo <= out["fraction_in_band"] <= hi
