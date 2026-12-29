"""Recalage des probabilités sur un site : apprentissage, liaison à la tête, refus (données fictives)."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from src.pipeline.site_calibration import (
    MIN_PATIENTS,
    MIN_THRESHOLD_IMAGES,
    SCHEMA,
    SCHEMA_V1,
    SiteCalibration,
    fit,
    logit,
    site_threshold,
)

HEAD = "a" * 64


def synthetic(patients: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deux images par patient ; scores trop hauts, comme le dépistage servi hors site."""
    rng = np.random.default_rng(seed)
    sick = rng.integers(0, 2, patients).repeat(2)
    true_p = np.where(sick == 1, 0.7, 0.2)
    y = (rng.random(len(sick)) < true_p).astype(int)
    p = 1 / (1 + np.exp(-(logit(true_p) / 2 + 1.5)))  # mal calibré : a = 2, b = -3 le corrige
    return y, p, np.arange(patients).repeat(2)


def test_fit_corrects_a_known_distortion():
    y, p, _ = synthetic(4000)
    params = fit(y, p)
    assert params["a"] == pytest.approx(2.0, abs=0.25) and params["b"] == pytest.approx(-3.0, abs=0.4)
    with pytest.raises(ValueError, match="avec et sans"):
        fit(np.zeros(10), np.full(10, 0.3))


def test_calibration_is_bound_to_its_head(tmp_path):
    path = tmp_path / "recalage.json"
    data = {"schema": SCHEMA, "finding": "DR", "head_sha256": HEAD, "a": 2.0, "b": -3.0, "patients": 80, "site": "X"}
    path.write_text(json.dumps(data), encoding="utf-8")
    site = SiteCalibration(path, HEAD)
    assert site(0.5) == pytest.approx(1 / (1 + np.exp(3.0)))
    with pytest.raises(ValueError, match="autre tête"):
        SiteCalibration(path, "b" * 64)
    path.write_text(json.dumps({**data, "a": -1.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalides"):
        SiteCalibration(path, HEAD)
    path.write_text(json.dumps({**data, "finding": "MYA"}), encoding="utf-8")
    with pytest.raises(ValueError, match="pas un recalage"):
        SiteCalibration(path, HEAD)


def export(p: np.ndarray, extra: list[dict] | None = None) -> dict:
    items = [
        {
            "image": f"im{i}.jpg",
            "image_sha256": f"{i:016x}",
            "quality": {"usable": True},
            "modality": {"agrees": True},
            "findings": {"DR": {"probability": float(v)}},
        }
        for i, v in enumerate(p)
    ]
    return {
        "schema": "visual-health/predictions-v3",
        "provenance": {"head_sha256": HEAD},
        "predictions": items + (extra or []),
    }


def run_script(tmp_path, monkeypatch, predictions: dict, labels: pd.DataFrame, *extra: str) -> dict:
    import scripts.recaler_site as recaler

    pred, lab, out = tmp_path / "pred.json", tmp_path / "etiquettes.csv", tmp_path / "recalage.json"
    pred.write_text(json.dumps(predictions), encoding="utf-8")
    labels.to_csv(lab, index=False)
    argv = [
        "recaler_site.py",
        "--predictions",
        str(pred),
        "--labels",
        str(lab),
        "--site",
        "Site test",
        "--out",
        str(out),
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    recaler.main()
    return json.loads(out.read_text(encoding="utf-8"))


def test_script_learns_from_usable_images_only(tmp_path, monkeypatch):
    y, p, patients = synthetic(300)
    unusable = [
        {"image": "refusee.jpg", "image_sha256": "r" * 16, "rejected": True, "findings": {}},
        {
            "image": "peau.jpg",
            "image_sha256": "s" * 16,
            "modality": {"agrees": False},
            "findings": {"DR": {"probability": 0.99}},
        },
    ]
    labels = pd.DataFrame({"image_sha256": [f"{i:016x}" for i in range(len(p))], "patient": patients, "dr": y})
    labels = pd.concat(
        [labels, pd.DataFrame({"image_sha256": ["r" * 16, "s" * 16], "patient": [-1, -2], "dr": [0, 0]})]
    )
    saved = run_script(tmp_path, monkeypatch, export(p, unusable), labels)
    assert saved["images"] == len(p) and saved["patients"] == 300 and saved["head_sha256"] == HEAD
    assert saved["a"] == pytest.approx(2.0, abs=0.6) and saved["site"] == "Site test"
    assert SiteCalibration(tmp_path / "recalage.json", HEAD).patients == 300


def test_script_refuses_too_few_patients_and_bad_labels(tmp_path, monkeypatch):
    y, p, patients = synthetic(MIN_PATIENTS - 1)
    labels = pd.DataFrame({"image": [f"im{i}.jpg" for i in range(len(p))], "patient": patients, "dr": y})
    with pytest.raises(SystemExit, match=f"au moins {MIN_PATIENTS}"):
        run_script(tmp_path, monkeypatch, export(p), labels)
    with pytest.raises(SystemExit, match="0 ou 1"):
        run_script(tmp_path, monkeypatch, export(p), labels.assign(dr=2))
    with pytest.raises(SystemExit, match="deux fois"):
        run_script(tmp_path, monkeypatch, export(p), pd.concat([labels, labels.head(1)]))
    twice = export(p)
    twice["predictions"].append(dict(twice["predictions"][0]))
    with pytest.raises(SystemExit, match="compterait double"):
        run_script(tmp_path, monkeypatch, twice, labels)
    with pytest.raises(SystemExit, match="schéma"):
        run_script(tmp_path, monkeypatch, {**export(p), "schema": "visual-health/predictions-v2"}, labels)


def test_script_refuses_what_the_audit_of_24_december_reproduced(tmp_path, monkeypatch):
    y, p, patients = synthetic(300)
    labels = pd.DataFrame({"image": [f"im{i}.jpg" for i in range(len(p))], "patient": patients, "dr": y})
    renamed = export(p)
    renamed["predictions"][1]["image_sha256"] = renamed["predictions"][0]["image_sha256"]
    with pytest.raises(SystemExit, match="même contenu sous deux noms"):
        run_script(tmp_path, monkeypatch, renamed, labels)
    for blank in (None, "   "):
        with pytest.raises(SystemExit, match="sans `patient`"):
            run_script(tmp_path, monkeypatch, export(p), labels.assign(patient=[blank, *patients[1:]]))
    for bad in (float("nan"), 1.5, -0.1):
        with pytest.raises(SystemExit, match=r"hors de \[0, 1\]"):
            run_script(tmp_path, monkeypatch, export(np.array([bad, *p[1:]])), labels)
    with pytest.raises(SystemExit, match="avec et sans"):
        run_script(tmp_path, monkeypatch, export(p), labels.assign(dr=0))


def test_identifiers_are_compared_without_surrounding_spaces(tmp_path, monkeypatch, capsys):
    y, p, patients = synthetic(MIN_PATIENTS)
    names = [str(n) for n in patients]
    names[-2:] = [f" {patients[0]} "] * 2  # le dernier patient est en réalité le premier : 49 patients réels
    labels = pd.DataFrame({"image": [f"im{i}.jpg" for i in range(len(p))], "patient": names, "dr": y})
    with pytest.raises(SystemExit, match=f"{MIN_PATIENTS - 1} patients appariés"):
        run_script(tmp_path, monkeypatch, export(p), labels)
    y, p, patients = synthetic(300)
    labels = pd.DataFrame({"image": [f" im{i}.jpg" for i in range(len(p))], "patient": patients, "dr": y})
    saved = run_script(
        tmp_path,
        monkeypatch,
        export(p, [{"image": "seule.jpg", "image_sha256": "z" * 16, "findings": {"DR": {"probability": 0.5}}}]),
        labels,
    )
    assert saved["images"] == len(p)
    assert "1 prédiction(s) utilisable(s) sans étiquette, 0 étiquette(s)" in capsys.readouterr().out


def test_inverted_scores_fail_without_replacing_a_valid_calibration(tmp_path, monkeypatch):
    y, p, patients = synthetic(300)
    labels = pd.DataFrame({"image": [f"im{i}.jpg" for i in range(len(p))], "patient": patients, "dr": y})
    valid = run_script(tmp_path, monkeypatch, export(p), labels)
    with pytest.raises(SystemExit, match="pente positive"):
        run_script(tmp_path, monkeypatch, export(1 - p), labels)
    assert json.loads((tmp_path / "recalage.json").read_text(encoding="utf-8")) == valid
    assert not (tmp_path / "recalage.json.tmp").exists()


def test_site_threshold_keeps_the_target_sensitivity():
    y, p, _ = synthetic(300)
    threshold = site_threshold(y, p)
    assert (p[y == 1] >= threshold).mean() >= 0.90
    assert (p[y == 1] >= np.nextafter(threshold, 1.0)).mean() < 0.90  # le plus strict qui tient la cible


def verified(data):
    proof = dict(
        threshold=data["threshold"],
        head_sha256=data["head_sha256"],
        patients=60,
        images=70,
        unit="image",
        patients_with_dr=30,
        min_per_class=20,
        sensitivity=0.92,
        min_sensitivity=0.90,
        false_alert_rate=0.15,
        max_false_alert_rate=0.20,
    )
    return {
        **data,
        "patients_with_dr": 40,
        "validation": proof,
        "images": max(MIN_THRESHOLD_IMAGES, data["patients"]),
        "candidate_threshold": data["threshold"],
    }


def test_threshold_is_read_from_v3_files_only_and_checked(tmp_path):
    path = tmp_path / "recalage.json"
    data = {"finding": "DR", "head_sha256": HEAD, "a": 1.0, "b": 0.0, "patients": 80, "threshold": 0.4}
    path.write_text(json.dumps({**data, "schema": SCHEMA}), encoding="utf-8")
    with pytest.raises(ValueError, match="validation séparée"):
        SiteCalibration(path, HEAD)
    path.write_text(json.dumps(verified({**data, "schema": SCHEMA})), encoding="utf-8")
    assert SiteCalibration(path, HEAD).threshold == 0.4
    path.write_text(json.dumps({**data, "schema": SCHEMA_V1}), encoding="utf-8")
    assert SiteCalibration(path, HEAD).threshold is None  # v1 : probabilité seulement, comme avant
    for bad in (1.5, -0.1, "0.4", True):
        path.write_text(json.dumps({**data, "schema": SCHEMA, "threshold": bad}), encoding="utf-8")
        with pytest.raises(ValueError, match="seuil du site invalide"):
            SiteCalibration(path, HEAD)
    path.write_text(json.dumps({**data, "schema": SCHEMA}).replace("0.4", "NaN"), encoding="utf-8")
    with pytest.raises(ValueError, match="seuil du site invalide"):
        SiteCalibration(path, HEAD)


def test_script_writes_a_site_threshold_from_enough_images(tmp_path, monkeypatch, capsys):
    y, p, patients = synthetic(300)
    labels = pd.DataFrame({"image": [f"im{i}.jpg" for i in range(len(p))], "patient": patients, "dr": y})
    saved = run_script(tmp_path, monkeypatch, export(p), labels)
    assert saved["schema"] == SCHEMA and saved["candidate_threshold"] == pytest.approx(site_threshold(y, p))
    assert SiteCalibration(tmp_path / "recalage.json", HEAD).threshold is None
    assert "fausses alertes pour 100 images" in capsys.readouterr().out
    assert run_script(tmp_path, monkeypatch, export(p), labels, "--sans-seuil")["threshold"] is None
    y, p, patients = (
        y[::2][: MIN_THRESHOLD_IMAGES - 1],
        p[::2][: MIN_THRESHOLD_IMAGES - 1],
        np.arange(MIN_THRESHOLD_IMAGES - 1),
    )
    labels = pd.DataFrame({"image": [f"im{i}.jpg" for i in range(len(p))], "patient": patients, "dr": y})
    assert run_script(tmp_path, monkeypatch, export(p), labels)["threshold"] is None
    assert "pas de seuil du site" in capsys.readouterr().out


def test_activation_needs_disjoint_patients_and_both_classes(tmp_path, monkeypatch):
    y = np.arange(100) % 2
    table = pd.DataFrame({"image": [f"im{i}.jpg" for i in range(100)], "patient": np.arange(100), "dr": y})
    scores = export(y * 0.8 + 0.1)
    one = table.assign(dr=[0] * 99 + [1])
    assert run_script(tmp_path, monkeypatch, scores, one)["threshold"] is None
    vp, vl = tmp_path / "v.json", tmp_path / "v.csv"
    other = export(y * 0.8 + 0.1)
    for i, item in enumerate(other["predictions"]):
        item["image_sha256"] = f"{i + 1000:016x}"
    vp.write_text(json.dumps(other), encoding="utf-8")
    table.to_csv(vl, index=False)
    opts = [
        "--validation-predictions",
        str(vp),
        "--validation-labels",
        str(vl),
        "--min-par-classe",
        "20",
        "--sensibilite-min",
        ".90",
        "--fausses-alertes-max",
        ".2",
    ]
    with pytest.raises(SystemExit, match="commun"):
        run_script(tmp_path, monkeypatch, scores, table, *opts)
    table.assign(patient=table.patient + 100).to_csv(vl, index=False)
    with pytest.raises(SystemExit, match="effectifs"):
        run_script(tmp_path, monkeypatch, scores, one, *opts)
    saved = run_script(tmp_path, monkeypatch, scores, table, *opts)
    active = tmp_path / "recalage.json"
    assert SiteCalibration(active, HEAD).threshold == saved["candidate_threshold"]
    assert saved["validation"]["sensitivity"] == 1 and (tmp_path / "recalage.json.previous").exists()
    ci = saved["validation"]["bootstrap_ci95"]
    assert ci["valid_draws"] == 1000 and ci["sensitivity"] == [1, 1]
    for key, value in (("min_sensitivity", 0), ("max_false_alert_rate", 1), ("unit", "patient"), ("images", 2)):
        broken = tmp_path / "broken.json"
        broken.write_text(json.dumps({**saved, "validation": {**saved["validation"], key: value}}), encoding="utf-8")
        with pytest.raises(ValueError):
            SiteCalibration(broken, HEAD)
    for batch in (other, scores):
        item = batch["predictions"][0]
        item["modality"] = None
        vp.write_text(json.dumps(other), encoding="utf-8")
        with pytest.raises(SystemExit, match="modalité"):
            run_script(tmp_path, monkeypatch, scores, table, *opts)
        item["modality"] = {"agrees": True}
    vp.write_text(json.dumps(other), encoding="utf-8")
    table.iloc[1:].assign(patient=table.patient + 100).to_csv(vl, index=False)
    with pytest.raises(SystemExit, match="appariement incomplet"):
        run_script(tmp_path, monkeypatch, scores, table, *opts)
    table.assign(patient=table.patient + 100, dr=1 - y).to_csv(vl, index=False)
    with pytest.raises(SystemExit, match="objectifs"):
        run_script(tmp_path, monkeypatch, scores, table, *opts)
    assert json.loads(active.read_text(encoding="utf-8")) == saved
