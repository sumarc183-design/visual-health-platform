"""Décision par patient (`predict.py --dr-screening --patient-eyes`), règle B du plan."""

import json
import sys
from pathlib import Path

import pytest

import predict
from src.pipeline.patient_decision import ONE_EYE, PatientRule, load_patient_rule

SERVED_HEAD = Path("heads/dr_screening_green_head.pt")
SERVED_THRESHOLDS = Path("results/decision_dr_screening.json")


def test_mean_per_eye_then_max_of_eyes():
    rule = PatientRule(0.178, {})
    out = rule.decide(["G", "G", "D", "D"], [0.059, 0.169, 0.094, 0.105])
    assert out["eyes"]["G"]["score"] == pytest.approx(0.114)
    assert out["score"] == pytest.approx(0.114) and out["refer"] is False  # le maximum par image (0,169) aurait adressé
    assert rule.decide(["G", "D"], [0.10, 0.30])["refer"] is True


def test_rejected_images_are_left_out_and_one_eye_is_flagged():
    rule = PatientRule(0.178, {})
    out = rule.decide(["G", "D", "D"], [0.40, None, None])
    assert out["eyes"] == {"G": {"images": 1, "score": 0.40}} and out["refer"] is True
    assert ONE_EYE in out["warnings"]
    none = rule.decide(["G", "D"], [None, None])
    assert none["refer"] is None and none["score"] is None


def test_unknown_eye_or_wrong_length_is_refused():
    rule = PatientRule(0.178, {})
    with pytest.raises(ValueError):
        rule.decide(["L"], [0.1])
    with pytest.raises(ValueError):
        rule.decide(["G", "D"], [0.1])


def test_rule_is_bound_to_the_served_head_and_its_thresholds(tmp_path):
    rule = load_patient_rule(SERVED_HEAD, SERVED_THRESHOLDS)
    archived = json.loads(Path("results/dr_screening_patient.json").read_text(encoding="utf-8"))
    assert rule.threshold == archived["threshold_B_patient"]
    other = tmp_path / "decision.json"
    other.write_text(SERVED_THRESHOLDS.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="seuils par image"):
        load_patient_rule(SERVED_HEAD, other)


@pytest.mark.parametrize(
    "argv",
    [
        ["a.jpg", "--patient-eyes", "G"],  # sans --dr-screening
        ["a.jpg", "b.jpg", "--dr-screening", "--patient-eyes", "G"],  # une lettre manque
    ],
)
def test_cli_refuses_inconsistent_patient_options(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["predict.py", *argv])
    with pytest.raises(SystemExit):
        predict.main()
