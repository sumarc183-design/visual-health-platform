"""Décision par patient (`predict.py --dr-screening --patient-eyes`), règle B du plan."""

import json
import sys
from pathlib import Path

import pytest

import predict
from src.pipeline.patient_decision import FLAGGED, ONE_EYE, PatientRule, load_patient_rule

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
    assert out["eyes"] == {"G": {"images": 1, "score": 0.40, "flagged": False}} and out["refer"] is None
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


def test_a_flagged_image_in_the_decisive_eye_suspends_the_decision():
    """Audit du 18 déc. : œil gauche accepté à 0,03, œil droit signalé à 0,94, adressé sans réserve."""
    rule = PatientRule(0.178, {})
    out = rule.decide(["G", "D"], [0.03, 0.94], [False, True])
    assert out["refer"] is None and out["decisive_eye"] == "D" and FLAGGED in out["warnings"]
    assert out["flagged_images"] == 1 and out["usable_eyes"] == 2 and out["eyes"]["D"]["flagged"]


def test_a_flagged_image_outside_the_decisive_eye_suspends_the_decision():
    rule = PatientRule(0.178, {})
    out = rule.decide(["G", "D"], [0.03, 0.94], [True, False])
    assert out["refer"] is None and FLAGGED in out["warnings"] and out["flagged_images"] == 1


def test_flags_on_rejected_images_and_all_flagged_cases():
    rule = PatientRule(0.178, {})
    rejected = rule.decide(["G", "D"], [None, 0.05], [True, False])
    assert rejected["flagged_images"] == 0 and rejected["refer"] is None
    both = rule.decide(["G", "D"], [0.30, 0.94], [True, True])
    assert both["refer"] is None and both["flagged_images"] == 2
    nothing = rule.decide(["G", "D"], [None, None], [True, True])
    assert nothing["refer"] is None and nothing["usable_eyes"] == 0
    with pytest.raises(ValueError):
        rule.decide(["G", "D"], [0.1, 0.2], [True])


def test_k1_gets_rule_b_only_from_its_own_measure_with_criteria_met(tmp_path):
    """Passage à K1 : la règle B n'est servie qu'après sa mesure (docs/plans/k1_par_patient.md)."""
    import torch

    from src.models.classifier_head import head_sha256
    from src.models.embedding_cache import file_fingerprint
    from src.pipeline.patient_decision import RESULT_K1, PatientRuleUnavailable
    from src.pipeline.registry import REGISTRY

    entry = REGISTRY["dr_screening"]
    with pytest.raises(PatientRuleUnavailable, match="pas encore mesurée"):
        load_patient_rule(entry.head, entry.thresholds, root=tmp_path)
    state = torch.load(entry.head, map_location="cpu", weights_only=True)["state_dict"]
    served = {"head_sha256": head_sha256(state), "thresholds_fingerprint": file_fingerprint(entry.thresholds)}
    result = tmp_path / RESULT_K1
    result.parent.mkdir(parents=True)
    report = {"served_head": served, "threshold_B_patient": 0.06, "criteria_met": False}
    result.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(PatientRuleUnavailable, match="critères non atteints"):
        load_patient_rule(entry.head, entry.thresholds, root=tmp_path)
    result.write_text(json.dumps({**report, "criteria_met": True}), encoding="utf-8")
    assert load_patient_rule(entry.head, entry.thresholds, root=tmp_path).threshold == 0.06


@pytest.mark.parametrize("eyes", [["G", "D"], ["D", "G"]])
@pytest.mark.parametrize("flags", [[True, False], [False, True]])
def test_ties_do_not_depend_on_side_or_order(eyes, flags):
    out = PatientRule(0.1, {}).decide(eyes, [0.1, 0.1], flags)
    assert out["decisive_eye"] is None and out["refer"] is None
    assert out["decision"] is None and FLAGGED in out["warnings"]
    assert PatientRule(0.1, {}).decide(eyes, [0.1, 0.1])["decision"] == "positif"


@pytest.mark.parametrize("bad", [1.01, -0.01, True, "NaN", float("nan"), float("inf"), "0.5", None])
def test_bad_patient_threshold_disables_rule(tmp_path, bad):
    report = json.loads(Path("results/dr_screening_patient.json").read_text(encoding="utf-8"))
    path = tmp_path / "report.json"
    path.write_text(json.dumps({**report, "threshold_B_patient": bad}), encoding="utf-8")
    with pytest.raises(ValueError, match="seuil patient"):
        load_patient_rule(SERVED_HEAD, SERVED_THRESHOLDS, result=path)
    if bad is not None:
        with pytest.raises(ValueError, match="score patient"):
            PatientRule(0.5, {}).decide(["G", "D"], [0.99, bad])
    path.write_text(json.dumps({**report, "criteria_met": "false"}), encoding="utf-8")
    with pytest.raises(ValueError, match="critères"):
        load_patient_rule(SERVED_HEAD, SERVED_THRESHOLDS, result=path)
