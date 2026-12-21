"""Chaîne peau de predict.py (tête DINOv2, sans contrôle qualité), avec un faux modèle
léger à la place de DINOv2-B : vérifie le câblage, pas les poids."""

import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

import src.pipeline.inference as inference
from src.data.fundus_preprocess import PREPROCESS_VERSION
from src.data.isic_dataset import CLASS_NAMES, load_skin_image
from src.models.classifier_head import MultiLabelHead
from src.models.embedding_cache import file_fingerprint

DIM = 8


class FakeDINOv2(torch.nn.Module):
    """Moyenne des pixels par canal, projetée sur DIM dimensions."""

    embedding_dim = DIM

    def __init__(self, checkpoint_path, img_size=224):
        super().__init__()
        torch.manual_seed(0)
        self.proj = torch.nn.Linear(3, DIM)

    def forward(self, x):
        return self.proj(x.mean(dim=(2, 3)))


@pytest.fixture
def skin(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "DINOv2Backbone", FakeDINOv2)
    checkpoint = tmp_path / "dinov2.pth"
    checkpoint.write_bytes(b"faux poids")
    torch.manual_seed(1)
    head = MultiLabelHead(DIM, len(CLASS_NAMES))
    head_path = tmp_path / "skin_head.pt"
    torch.save(
        {
            "state_dict": head.state_dict(),
            "class_names": CLASS_NAMES,
            "modality": "dermoscopy",
            "backbone": "dinov2",
            "image_size": 224,
            "preprocess": "skin",
            "preprocess_version": PREPROCESS_VERSION,
            "checkpoint_sha256": file_fingerprint(checkpoint),
        },
        head_path,
    )
    image = tmp_path / "lesion.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8)).save(image)
    return {"head": head, "head_path": head_path, "checkpoint": checkpoint, "image": image}


def test_skin_head_uses_skin_preprocessing_and_skin_quality(skin, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("contrôle qualité fond d'œil appelé sur une image de peau")

    monkeypatch.setattr(inference, "check_fundus_file", forbidden)
    predictor = inference.Predictor(skin["head_path"], skin["checkpoint"])
    assert predictor.modality == "dermoscopy"
    prediction = predictor.predict(skin["image"])
    assert prediction.quality["usable"] and not prediction.rejected
    assert predictor.blur_threshold == inference.DEFAULT_SKIN_BLUR_THRESHOLD
    x = load_skin_image(skin["image"], 224).unsqueeze(0)
    expected = torch.sigmoid(skin["head"](FakeDINOv2(None)((x - inference.IMAGENET_MEAN) / inference.IMAGENET_STD)))[0]
    got = [prediction.findings[c]["probability"] for c in CLASS_NAMES]
    assert np.allclose(got, expected.detach().numpy(), atol=1e-6)
    assert all(f["decision"] is None for f in prediction.findings.values())


def test_skin_head_refuses_another_checkpoint(skin, tmp_path):
    other = tmp_path / "autre.pth"
    other.write_bytes(b"autres poids")
    with pytest.raises(ValueError, match="checkpoint"):
        inference.Predictor(skin["head_path"], other)


def test_cli_prints_probabilities_without_thresholds(skin, monkeypatch, capsys, tmp_path):
    import predict

    out = tmp_path / "pred.json"
    argv = ["predict.py", str(skin["image"]), "--head", str(skin["head_path"])]
    absent = tmp_path / "absent.pth"
    argv += ["--checkpoint", str(skin["checkpoint"]), "--router-checkpoint", str(absent), "--out", str(out)]
    argv.append("--dermoscopie")
    monkeypatch.setattr(sys, "argv", argv)
    predict.main()
    assert "score seul (pas de seuil)" in capsys.readouterr().out
    result = json.loads(out.read_text(encoding="utf-8"))["predictions"][0]
    assert result["quality"]["usable"]
    assert any("Type d'image non vérifié" in w for w in result["warnings"])  # contrôle actif par défaut


def test_blurred_skin_image_is_flagged_and_can_be_rejected(skin, tmp_path):
    from PIL import ImageFilter

    blurry = tmp_path / "floue.png"
    Image.open(skin["image"]).filter(ImageFilter.GaussianBlur(8)).save(blurry)
    predictor = inference.Predictor(skin["head_path"], skin["checkpoint"])
    flagged = predictor.predict(blurry)
    assert not flagged.quality["usable"] and any("flou" in w for w in flagged.warnings)
    assert predictor.predict(blurry, reject_unusable=True).rejected


def test_non_finite_probability_gives_no_decision(skin, monkeypatch):
    """Audit du 15 nov. : NaN >= seuil vaut faux ; la sortie doit être refusée, pas « négative »."""
    predictor = inference.Predictor(skin["head_path"], skin["checkpoint"])
    predictor.thresholds = dict.fromkeys(CLASS_NAMES, 0.5)
    nan = torch.full((len(CLASS_NAMES),), float("nan"))
    monkeypatch.setattr(predictor, "probabilities", lambda path: nan)
    with pytest.raises(ValueError, match="non finies"):
        predictor.predict(skin["image"])


def test_head_with_non_finite_weights_is_refused(skin, tmp_path):
    artifact = torch.load(skin["head_path"], weights_only=True)
    artifact["state_dict"]["fc.bias"][0] = float("inf")
    corrupt = tmp_path / "corrompue.pt"
    torch.save(artifact, corrupt)
    with pytest.raises(ValueError, match="non finis"):
        inference.Predictor(corrupt, skin["checkpoint"])


def test_quality_warning_is_refused_for_skin(skin, monkeypatch, tmp_path):
    """Le détecteur qualité est appris sur des fonds d'œil : jamais appliqué à la peau."""
    import predict

    argv = ["predict.py", str(skin["image"]), "--head", str(skin["head_path"]), "--checkpoint"]
    argv += [str(skin["checkpoint"]), "--no-modality-check", "--quality-warning"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        predict.main()


def _argv(skin, tmp_path, *more):
    argv = ["predict.py", *more, "--head", str(skin["head_path"]), "--checkpoint", str(skin["checkpoint"])]
    return [*argv, "--router-checkpoint", str(tmp_path / "absent.pth")]


def test_skin_head_given_by_path_still_needs_the_declaration(skin, monkeypatch, capsys, tmp_path):
    """Audit du 15 déc. : `--head` contournait `--dermoscopie`."""
    import predict

    monkeypatch.setattr(sys, "argv", _argv(skin, tmp_path, str(skin["image"])))
    with pytest.raises(SystemExit) as stop:
        predict.main()
    captured = capsys.readouterr()
    assert stop.value.code == 2 and "dermatoscope" in captured.err and "score" not in captured.out


def test_unreadable_image_does_not_lose_the_batch(skin, monkeypatch, capsys, tmp_path):
    import predict
    from src.pipeline.registry import SKIN_WARNING

    broken, out = tmp_path / "cassee.jpg", tmp_path / "pred.json"
    broken.write_bytes(b"pas une image")
    images = [str(broken), str(skin["image"]), str(tmp_path / "absente.jpg")]
    monkeypatch.setattr(sys, "argv", _argv(skin, tmp_path, *images, "--dermoscopie", "--out", str(out)))
    with pytest.raises(SystemExit, match="2 image"):
        predict.main()
    first, second, third = json.loads(out.read_text(encoding="utf-8"))["predictions"]
    assert "illisible" in first["error"] and first["findings"] == {} and "non lue" in first["status"]
    assert "introuvable" in third["error"]
    assert "error" not in second and len(second["findings"]) == len(CLASS_NAMES)
    assert SKIN_WARNING in second["warnings"]


@pytest.mark.parametrize("agrees", [True, False])
def test_no_map_when_the_router_disagrees(skin, monkeypatch, tmp_path, agrees):
    import predict
    import src.pipeline.modality_check as modality_check

    class FakeRouter:
        def __init__(self, head, checkpoint):
            self.checkpoint_sha256, self.checkpoint_check = "0" * 16, "fait"

        def __call__(self, image, declared):
            report = {"declared": declared, "agrees": agrees}
            return type("Seen", (), {"to_dict": lambda self: report, "warning": None})()

    monkeypatch.setattr(modality_check, "ModalityCheck", FakeRouter)
    present, out, maps = tmp_path / "routeur.pt", tmp_path / "pred.json", tmp_path / "cartes"
    present.write_bytes(b"x")
    argv = _argv(skin, tmp_path, str(skin["image"]), "--dermoscopie", "--explain", str(maps), "--out", str(out))
    argv += ["--router-checkpoint", str(present), "--router-head", str(present)]
    monkeypatch.setattr(sys, "argv", argv)
    predict.main()
    result = json.loads(out.read_text(encoding="utf-8"))["predictions"][0]
    assert ("explanations" in result) is agrees and (predict.MAPS_HIDDEN in result["warnings"]) is not agrees
