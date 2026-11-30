"""Avertissement qualité (`predict.py --quality-warning`) : détecteur archivé appliqué tel quel."""

import numpy as np
import pytest
import torch
from PIL import Image

import src.pipeline.quality_warning as qw
from src.models.embedding_cache import file_fingerprint


class FixedBackbone:
    """Remplace DINOv2-B : un embedding fixe, et garde la dernière entrée vue."""

    def __init__(self, embedding):
        self.embedding = torch.as_tensor(embedding, dtype=torch.float32)[None]
        self.seen = None

    def __call__(self, x):
        self.seen = x
        return self.embedding


@pytest.fixture
def files(tmp_path, monkeypatch):
    dim = 4
    detector = tmp_path / "detector.npz"
    np.savez(
        detector,
        coef=np.array([[1.0, -1.0, 0.0, 2.0]]),
        intercept=np.array([0.5]),
        scaler_mean=np.zeros(dim),
        scaler_scale=np.full(dim, 2.0),
    )
    checkpoint = tmp_path / "dinov2.pth"
    checkpoint.write_bytes(b"poids")
    image = tmp_path / "fundus.png"
    yy, xx = np.mgrid[:300, :300]
    rgb = np.zeros((300, 300, 3), np.uint8)
    rgb[(yy - 150) ** 2 + (xx - 150) ** 2 < 130**2] = (180, 90, 40)
    Image.fromarray(rgb).save(image)
    monkeypatch.setattr(qw, "DETECTOR_SHA256", file_fingerprint(detector))
    monkeypatch.setattr(qw, "CHECKPOINT_SHA256", file_fingerprint(checkpoint))
    return detector, checkpoint, image


def test_score_is_the_archived_logistic_regression(files):
    detector, checkpoint, image = files
    x = np.array([2.0, 0.0, 0.0, 4.0])
    warning = qw.QualityWarning(checkpoint, detector, backbone=FixedBackbone(x))
    opinion = warning(image)
    expected = 1 / (1 + np.exp(-((x / 2.0) @ np.array([1.0, -1.0, 0.0, 2.0]) + 0.5)))
    assert opinion.score == pytest.approx(expected)
    assert opinion.flagged == (expected >= qw.THRESHOLD)
    assert opinion.to_dict()["threshold"] == qw.THRESHOLD
    seen = warning.backbone.seen
    assert seen.shape == (1, 3, 224, 224) and torch.isfinite(seen).all()  # 224 px, normalisée ImageNet


def test_flag_follows_threshold(files):
    detector, checkpoint, image = files
    low = qw.QualityWarning(checkpoint, detector, backbone=FixedBackbone([-20.0, 20.0, 0.0, -20.0]))(image)
    high = qw.QualityWarning(checkpoint, detector, backbone=FixedBackbone([20.0, -20.0, 0.0, 20.0]))(image)
    assert not low.flagged and high.flagged


def test_other_detector_or_checkpoint_is_refused(files, tmp_path):
    detector, checkpoint, _ = files
    other = tmp_path / "other.pth"
    other.write_bytes(b"autres poids")
    with pytest.raises(ValueError, match="checkpoint DINOv2"):
        qw.QualityWarning(other, detector, backbone=FixedBackbone(np.zeros(4)))
    changed = tmp_path / "changed.npz"
    changed.write_bytes(detector.read_bytes() + b"x")
    with pytest.raises(ValueError, match="détecteur de qualité"):
        qw.QualityWarning(checkpoint, changed, backbone=FixedBackbone(np.zeros(4)))


def test_served_fingerprint_is_the_validated_one():
    """L'empreinte attendue est celle validée sur DDR (results/quality_ddr_validation.json, versionné)."""
    import json

    validated = json.loads(open("results/quality_ddr_validation.json", encoding="utf-8").read())
    assert validated["detector"]["sha256"] == qw.DETECTOR_SHA256


@pytest.mark.skipif(not qw.DETECTOR.is_file(), reason="détecteur local non versionné absent (checkout propre, CI)")
def test_local_detector_matches_the_validated_one():
    """Quand le fichier local est présent, c'est bien celui validé sur DDR."""
    assert file_fingerprint(qw.DETECTOR) == qw.DETECTOR_SHA256


def test_missing_detector_gives_a_clear_error(files, tmp_path):
    _, checkpoint, _ = files
    with pytest.raises(FileNotFoundError, match="non versionné"):
        qw.QualityWarning(checkpoint, tmp_path / "absent.npz", backbone=FixedBackbone(np.zeros(4)))


def test_validation_scripts_use_the_served_detector():
    """Une seule implémentation : les scripts de validation DDR appliquent le détecteur servi,
    avec le même seuil, le même checkpoint et la même préparation d'image."""
    import scripts.quality_ddr_validation as ddr
    from scripts.quality_learned_detector import TRANSFORM

    assert ddr.Detector is qw.QualityDetector
    assert ddr.WARNING_THRESHOLD == qw.THRESHOLD and ddr.DETECTOR == qw.DETECTOR
    assert ddr.DEEPDRID_CACHE["checkpoint_sha256"] == qw.CHECKPOINT_SHA256
    assert TRANSFORM == qw.TRANSFORM


def test_served_detector_reproduces_its_archived_scores_on_its_own_embeddings(files):
    detector, _, _ = files
    X = np.array([[0.0, 0.0, 0.0, 0.0], [2.0, -2.0, 1.0, 4.0]])
    expected = 1 / (1 + np.exp(-(np.array([0.0, 1.0 + 1.0 + 4.0]) + 0.5)))
    assert np.allclose(qw.QualityDetector(detector)(X), expected)
    assert qw.QualityDetector(detector).val_scores is None
