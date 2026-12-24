"""Évaluation du plan `docs/plans/valeur_ajoutee_peau.md`, sur données synthétiques seulement."""

import numpy as np
import pytest
import torch

import scripts.valeur_ajoutee_peau as vap
from scripts.modele_classique_peau import ARCHITECTURE, IMAGE_SIZE, ClassicSkin
from src.data.isic_dataset import CLASS_NAMES, SKIN_TRANSFORM


def synthetic(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = np.eye(8, dtype=np.float32)[rng.integers(0, 8, n)]
    good = np.clip(y * 0.6 + rng.random((n, 8)) * 0.5, 0, 1)
    noise = rng.random((n, 8))
    groups = [f"patient{i // 2}" for i in range(n)]
    return y, good, noise, groups


def test_false_alerts_reach_the_target_sensitivity():
    y, good, _, _ = synthetic()
    out = vap.false_alerts(y[:, 0], good[:, 0])
    assert out["sensitivity"] >= vap.TARGET and 0 <= out["false_alerts_per_100_non_melanoma"] <= 100


def test_compare_reports_each_model_and_the_paired_gaps():
    y, good, noise, groups = synthetic()
    out = vap.compare(y, {"P": good, "KP1": noise, "KP3": noise}, groups)
    assert set(out) >= {"P", "KP1", "KP3", "P_minus_KP1", "P_minus_KP3", "positives"}
    assert out["P"]["melanoma"]["auroc"] > out["KP1"]["melanoma"]["auroc"]
    assert out["P_minus_KP1"]["melanoma"]["ci"][0] > 0
    assert out["P"]["macro"]["ci"][0] <= out["P"]["macro"]["auroc"] <= out["P"]["macro"]["ci"][1]


@pytest.mark.parametrize(
    ("kp1", "kp3", "line"),
    [
        ([0.01, 0.03], [0.01, 0.02], "P bat KP1 et KP3"),
        ([0.01, 0.03], [-0.01, 0.02], "P bat KP1, pas KP3"),
        ([-0.01, 0.02], [0.01, 0.02], "P ne bat pas KP1"),
        ([-0.05, -0.01], [-0.01, 0.02], "KP1 bat P"),
    ],
)
def test_verdict_follows_the_plan_table(kp1, kp3, line):
    derm = {"P_minus_KP1": {"melanoma": {"ci": kp1}}, "P_minus_KP3": {"melanoma": {"ci": kp3}}}
    assert vap.verdict(derm)["plan_line"] == line


def save_kp1(path, **changes):
    artifact = {
        "state_dict": ClassicSkin().state_dict(),
        "architecture": ARCHITECTURE,
        "image_size": IMAGE_SIZE,
        "transform": SKIN_TRANSFORM,
        "class_names": CLASS_NAMES,
        "best_epoch": 1,
    } | changes
    torch.save(artifact, path / "kp1_convnext_tiny.pt")


def test_kp1_with_another_configuration_is_refused(tmp_path):
    save_kp1(tmp_path)
    assert isinstance(vap.load_kp1(tmp_path), ClassicSkin)
    save_kp1(tmp_path, image_size=384)
    with pytest.raises(ValueError, match="configuration"):
        vap.load_kp1(tmp_path)


def test_each_step_runs_only_once(tmp_path, monkeypatch):
    frozen, report = tmp_path / "kp1.json", tmp_path / "rapport.json"
    frozen.write_text("{}", encoding="utf-8")
    report.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(vap, "FROZEN", frozen)
    monkeypatch.setattr(vap, "REPORT", report)
    with pytest.raises(SystemExit, match="figé"):
        vap.freeze(tmp_path, tmp_path)
    with pytest.raises(SystemExit, match="passage unique"):
        vap.report(None)


def test_report_refuses_weights_other_than_the_frozen_ones(tmp_path, monkeypatch):
    save_kp1(tmp_path)
    frozen = tmp_path / "kp1.json"
    frozen.write_text('{"kp1_sha256": "0000000000000000"}', encoding="utf-8")
    monkeypatch.setattr(vap, "FROZEN", frozen)
    monkeypatch.setattr(vap, "REPORT", tmp_path / "absent.json")

    class Args:
        kp1_dir = tmp_path

    with pytest.raises(ValueError, match="figés"):
        vap.report(Args())


def test_figer_tolerances_of_the_dated_addition():
    # Ajout daté du 24 décembre : bruit de la demi-précision de Kaggle, AUROC de validation identique.
    assert vap.VALIDATION_GAP == 1e-2
    assert vap.AUROC_GAP == 1e-4
