"""K1 servi comme les autres modèles : corps ConvNeXt figé + tête suivie par Git (passage à K1, 27 déc. 2026)."""

import json
from pathlib import Path

import pytest
import torch

from scripts.modele_classique import Classic
from scripts.save_k1_head import head_payload, split_gap
from src.data.fundus_preprocess import PREPROCESS_VERSION
from src.models.classifier_head import head_contract, head_sha256
from src.models.convnext_backbone import K1_ARCHITECTURE, K1_IMAGE_SIZE, ConvNeXtBackbone
from src.pipeline.registry import K1_CHECKPOINT, REGISTRY

ROOT = Path(__file__).resolve().parents[1]


def fake_k1(path: Path, **changes) -> Path:
    """Artefact au format de `scripts/modele_classique.py`, poids tirés au hasard."""
    torch.manual_seed(0)
    artifact = {
        "state_dict": Classic().state_dict(),
        "architecture": K1_ARCHITECTURE,
        "image_size": K1_IMAGE_SIZE,
        "preprocess": "crop-mask",
        "preprocess_version": PREPROCESS_VERSION,
        "best_epoch": 5,
        **changes,
    }
    torch.save(artifact, path)
    return path


def test_body_then_head_give_back_the_whole_network(tmp_path):
    checkpoint = fake_k1(tmp_path / "k1.pt")
    payload = head_payload(checkpoint)
    assert split_gap(checkpoint, payload) <= 1e-5
    assert payload["backbone"] == "convnext" and payload["class_names"] == ["DR"]
    assert ConvNeXtBackbone(checkpoint).embedding_dim == payload["state_dict"]["fc.weight"].shape[1]


def test_another_network_or_size_is_refused(tmp_path):
    with pytest.raises(ValueError, match="pas le réseau classique K1"):
        ConvNeXtBackbone(fake_k1(tmp_path / "autre.pt", image_size=224))
    with pytest.raises(ValueError, match="392"):
        ConvNeXtBackbone(fake_k1(tmp_path / "k1.pt"), img_size=224)


def test_served_screening_is_k1_with_bound_thresholds():
    entry = REGISTRY["dr_screening"]
    head = torch.load(ROOT / entry.head, map_location="cpu", weights_only=True)
    report = json.loads((ROOT / entry.thresholds).read_text(encoding="utf-8"))
    assert entry.checkpoint == K1_CHECKPOINT and head["backbone"] == "convnext"
    assert report["head_sha256"] == head_sha256(head["state_dict"])
    assert report["head_contract"] == head_contract(head)
    served = report["classes"]["DR"]["threshold_sensitivity"]
    assert served["threshold"] == pytest.approx(0.0452, abs=1e-4) and served["sensitivity"] >= 0.90
    assert REGISTRY["dr_screening_green"].status == "sur demande"


@pytest.mark.skipif(not (ROOT / K1_CHECKPOINT).exists(), reason="poids de K1 absents (hors dépôt)")
def test_served_head_is_the_last_layer_of_the_measured_k1():
    from scripts.green_etape1 import K1_FINGERPRINT
    from src.models.embedding_cache import file_fingerprint

    entry = REGISTRY["dr_screening"]
    assert file_fingerprint(ROOT / K1_CHECKPOINT) == K1_FINGERPRINT
    head = torch.load(ROOT / entry.head, map_location="cpu", weights_only=True)
    assert head["checkpoint_sha256"] == K1_FINGERPRINT
    assert head_sha256(head_payload(ROOT / K1_CHECKPOINT)["state_dict"]) == head_sha256(head["state_dict"])
