"""Zone « à revoir » du mélanome (`predict.py --skin --review-band`)."""

import json
import sys
from pathlib import Path

import pytest

import predict
from src.pipeline.review_band import ReviewBand, load_review_band

SERVED_HEAD = Path("heads/isic2019_panderm_head.pt")
SERVED_THRESHOLDS = Path("results/decision_isic2019_panderm.json")


def test_scores_near_the_threshold_are_flagged_on_both_sides():
    band = ReviewBand(0.0612, 0.2524, {})
    assert band.check(0.0612)["to_review"]
    assert band.check(0.065)["to_review"] and band.check(0.058)["to_review"]
    assert not band.check(0.30)["to_review"] and not band.check(0.01)["to_review"]
    assert band.check(0.0)["distance_logit"] > 0.2524  # score extrême : borné, pas d'erreur


def test_band_is_bound_to_the_served_head_and_its_threshold(tmp_path):
    band = load_review_band(SERVED_HEAD, SERVED_THRESHOLDS)
    archived = json.loads(Path("results/confidence_band.json").read_text(encoding="utf-8"))["skin"]
    assert band.width == archived["widths_logit"]["0.10"] and band.threshold == archived["threshold"]
    other = json.loads(SERVED_THRESHOLDS.read_text(encoding="utf-8"))
    other["classes"]["MEL"]["threshold_sensitivity"]["threshold"] = 0.07
    path = tmp_path / "decision.json"
    path.write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(ValueError, match="seuil du mélanome"):
        load_review_band(SERVED_HEAD, path)


def test_band_is_refused_when_the_criterion_was_not_met(tmp_path):
    report = json.loads(Path("results/confidence_band.json").read_text(encoding="utf-8"))
    report["skin"]["criterion_met"] = False
    path = tmp_path / "band.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="critère"):
        load_review_band(SERVED_HEAD, SERVED_THRESHOLDS, result=path)


def test_cli_refuses_review_band_without_skin(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["predict.py", "a.jpg", "--dr-screening", "--review-band"])
    with pytest.raises(SystemExit):
        predict.main()
