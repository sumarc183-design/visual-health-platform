"""Seuil « à adresser » servi à côté du seuil « toute rétinopathie » (décision 2 du 23 décembre)."""

import json
from pathlib import Path

import pytest
import torch

from src.models.classifier_head import head_sha256
from src.pipeline.inference import Prediction
from src.pipeline.referable import NO_REFER, REFER, RESULTS, SCHEMA, ReferableThreshold, apply_referable, find_referable

ROOT = Path(__file__).resolve().parents[1]
HEAD = "a" * 64


def write(path: Path, **changes) -> Path:
    data = {"schema": SCHEMA, "finding": "DR", "head_sha256": HEAD, "threshold": 0.13, **changes}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def prediction(p: float, decision: str | None, agrees: bool = True) -> Prediction:
    finding = {"probability": p, "threshold": 0.045, "decision": decision}
    return Prediction(image="x.png", quality={}, findings={"DR": finding}, modality={"agrees": agrees})


def test_referable_threshold_is_bound_to_its_head_and_checked(tmp_path):
    assert ReferableThreshold(write(tmp_path / "r.json"), HEAD).threshold == 0.13
    with pytest.raises(ValueError, match="autre tête"):
        ReferableThreshold(write(tmp_path / "r.json"), "b" * 64)
    for bad in (1.5, -0.1, "0.13", True, None):
        with pytest.raises(ValueError, match="invalide"):
            ReferableThreshold(write(tmp_path / "r.json", threshold=bad), HEAD)
    with pytest.raises(ValueError, match="pas un seuil"):
        ReferableThreshold(write(tmp_path / "r.json", schema="autre"), HEAD)


def test_referable_never_contradicts_the_any_dr_decision(tmp_path):
    rule = ReferableThreshold(write(tmp_path / "r.json"), HEAD)
    cases = [(0.5, "positif", REFER), (0.1, "positif", NO_REFER), (0.5, "négatif", NO_REFER)]
    for p, decision, expected in cases:  # « négatif » au-dessus du seuil : seuil du site plus haut
        pred = prediction(p, decision)
        apply_referable(pred, rule)
        result = pred.findings["DR"]["referable"]
        assert result["threshold"] == 0.13 and result["decision"] == expected and result["exploratory"]
    for pred in (prediction(0.5, None), prediction(0.5, "positif", agrees=False)):
        apply_referable(pred, rule)  # sans décision servie, ou image signalée par le routeur
        assert "referable" not in pred.findings["DR"]
    pred = prediction(0.5, "positif")
    apply_referable(pred, None)
    assert "referable" not in pred.findings["DR"]


def test_find_referable_follows_the_loaded_head(tmp_path):
    (tmp_path / RESULTS[0]).parent.mkdir(parents=True)
    write(tmp_path / RESULTS[0])
    assert find_referable(HEAD, root=tmp_path).threshold == 0.13
    assert find_referable("b" * 64, root=tmp_path) is None
    assert find_referable(HEAD, root=tmp_path / "vide") is None


def test_served_k1_head_has_the_published_referable_threshold():
    head = torch.load(ROOT / "heads/dr_screening_k1_head.pt", map_location="cpu", weights_only=True)
    rule = find_referable(head_sha256(head["state_dict"]), root=ROOT)
    published = json.loads((ROOT / "results/k1_a_adresser.json").read_text(encoding="utf-8"))
    assert rule.threshold == published["thresholds_fixed_on_eyepacs_validation"]["B_referable"]["K1"]
    green = torch.load(ROOT / "heads/dr_screening_green_head.pt", map_location="cpu", weights_only=True)
    assert find_referable(head_sha256(green["state_dict"]), root=ROOT) is None  # V : pas de seuil mesuré


def test_demo_shows_the_referable_decision(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import demo
    from tests.test_demo import png_bytes

    image = tmp_path / "image.png"
    image.write_bytes(png_bytes())
    rule = ReferableThreshold(write(tmp_path / "r.json"), HEAD)
    pred = prediction(0.5, "positif")
    pred.modality = None
    analyzer = demo.Analyzer("cpu", modality_check=False)
    monkeypatch.setattr(
        analyzer, "_predictor", lambda usage: SimpleNamespace(predict=lambda path: pred, modality="fundus")
    )
    opinion = SimpleNamespace(to_dict=lambda: {"agrees": True}, warning=None)
    monkeypatch.setattr(analyzer, "_check", lambda: (lambda *a, **kw: opinion, None))
    monkeypatch.setattr(analyzer, "_referable", lambda predictor: rule)
    out = analyzer("dr_screening", image)
    assert out["findings"]["DR"]["referable"]["decision"] == REFER
    assert "Grade ≥ 2 par image" in demo.page()


@pytest.mark.parametrize(
    "threshold,p,expected", [(0.39, 0.20, NO_REFER), (0.39, 0.39, REFER), (0.04, 0.13, REFER), (0.04, 0.1, NO_REFER)]
)
def test_effective_threshold_matches_both_conditions(tmp_path, threshold, p, expected):
    pred = prediction(p, "positif" if p >= threshold else "négatif")
    pred.findings["DR"].update(threshold=threshold, threshold_source="site")
    apply_referable(pred, ReferableThreshold(write(tmp_path / "r.json"), HEAD))
    r = pred.findings["DR"]["referable"]
    assert r["threshold"] == max(0.13, threshold) and r["nominal_threshold"] == 0.13
    assert r["decision"] == expected
    assert r["threshold_source"] == ("site" if threshold > 0.13 else "EyePACS")
