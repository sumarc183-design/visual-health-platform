"""Routeur sur photos de peau : parts par décision et critère, sur décisions synthétiques."""

import numpy as np

from scripts.routeur_photos_peau import PHOTO_SOURCES, criterion_met, shares


def _share(value, ci_high):
    return {"dermoscopy": {"value": value, "ci": [0.0, ci_high]}}


def test_shares_count_every_decision_with_group_ci():
    decided = np.array(["dermoscopy"] * 30 + ["unknown"] * 70)
    out = shares(decided, [f"g{i // 2}" for i in range(100)])
    assert out["n"] == 100 and out["groups"] == 50
    assert out["dermoscopy"]["count"] == 30 and out["unknown"]["value"] == 0.7
    assert out["fundus"]["count"] == 0
    low, high = out["dermoscopy"]["ci"]
    assert low < 0.3 < high


def test_criterion_needs_every_photo_source_and_isic_recall():
    ok = {"sources": {s: _share(0.02, 0.05) for s in PHOTO_SOURCES}, "control_isic": _share(0.97, 1.0)}
    assert criterion_met(ok)
    one_bad = {**ok, "sources": {**ok["sources"], "ddi": _share(0.06, 0.12)}}
    assert not criterion_met(one_bad)
    weak_control = {**ok, "control_isic": _share(0.94, 0.97)}
    assert not criterion_met(weak_control)
