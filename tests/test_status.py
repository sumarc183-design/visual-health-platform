"""Statut lisible de chaque prédiction (audit du 7 déc. 2026, P1) : un refus ou une absence
de décision n'est jamais présenté comme un négatif ; le score n'est pas un risque individuel."""

from src.pipeline.inference import SCORE_NOTE, STATUSES, Prediction


def _prediction(decisions, **kwargs):
    findings = {f"C{i}": {"probability": 0.5, "threshold": None, "decision": d} for i, d in enumerate(decisions)}
    return Prediction(image="x.png", quality={"usable": True}, findings=findings, **kwargs)


def test_each_situation_has_its_own_status():
    assert _prediction([], rejected=True).status() == STATUSES["rejected"]
    disagree = {"declared": "fundus", "decision": "skin", "agrees": False, "probabilities": {}}
    assert _prediction(["négatif"], modality=disagree).status() == STATUSES["modality"]
    assert _prediction(["négatif"]).status({"to_review": True}) == STATUSES["review"]
    assert _prediction([None, None]).status() == STATUSES["no_decision"]
    assert _prediction(["négatif", "positif"]).status({"to_review": False}) == STATUSES["analysed"]


def test_refusal_and_missing_decision_never_read_as_negative():
    for key in ("rejected", "no_decision"):
        assert "pas un négatif" in STATUSES[key]


def test_json_carries_status_score_note_and_review_band():
    out = _prediction(["positif"]).to_dict(review_band={"to_review": True})
    assert out["status"] == STATUSES["review"] and out["review_band"] == {"to_review": True}
    assert out["score_note"] == SCORE_NOTE and "non calibré" in SCORE_NOTE
    assert "review_band" not in _prediction(["positif"]).to_dict()


def test_bad_quality_or_missing_router_never_gives_a_verdict(tmp_path):
    from types import SimpleNamespace

    from src.pipeline.serving import analyse, maps_hidden

    path = tmp_path / "fake.png"
    path.write_bytes(b"test")
    for usable in (False, True):
        pred = _prediction(["négatif", "positif"])
        pred.quality["usable"] = usable
        predictor = SimpleNamespace(predict=lambda image, result=pred: result)
        result = analyse(predictor, path, require_router=usable)
        assert maps_hidden(result)
        assert all(row["decision"] is None for row in result.findings.values())
        assert "suspendue" in result.status()
