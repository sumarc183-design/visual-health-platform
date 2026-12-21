import numpy as np
import pytest
import torch

from src.pipeline.inference import Prediction
from src.pipeline.modality_check import opinion
from src.pipeline.modality_classifier import ModalityHead


def head_favouring(index: int) -> ModalityHead:
    head = ModalityHead(4)
    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.zero_()
        head.linear.bias[index] = 10.0
    return head


def test_agreement_gives_no_warning():
    seen = opinion(head_favouring(0), np.zeros((1, 4)))
    assert seen.decision == "fundus" and seen.agrees and seen.warning is None


def test_disagreement_warns_without_blocking():
    seen = opinion(head_favouring(1), np.zeros((1, 4)))
    assert seen.decision == "dermoscopy" and not seen.agrees
    assert "déclaré fond d'œil" in seen.warning and "quand même" in seen.warning


def test_low_confidence_is_reported_as_unknown():
    head = head_favouring(0)
    with torch.no_grad():
        head.linear.bias.zero_()  # trois classes à 1/3 : sous le seuil de 0,9
    seen = opinion(head, np.zeros((1, 4)))
    assert seen.decision == "unknown" and "type non reconnu" in seen.warning


def test_declared_type_must_be_a_specialist():
    with pytest.raises(ValueError):
        opinion(head_favouring(0), np.zeros((1, 4)), declared="unknown")


def test_prediction_dict_includes_modality_only_when_checked():
    p = Prediction(image="a.jpg", quality={}, findings={})
    assert "modality" not in p.to_dict()
    p.modality = {"declared": "fundus", "decision": "fundus"}
    assert p.to_dict()["modality"]["decision"] == "fundus"


@pytest.mark.parametrize("expected", ["a", None])
def test_router_reports_the_checkpoint_it_read_and_whether_it_was_checked(tmp_path, monkeypatch, expected):
    import src.pipeline.modality_check as mc
    from src.models.embedding_cache import file_fingerprint

    checkpoint = tmp_path / "dinov2.pth"
    checkpoint.write_bytes(b"poids")
    actual = file_fingerprint(checkpoint)
    meta = {} if expected is None else {"checkpoint_sha256": actual}
    monkeypatch.setattr(mc.ModalityHead, "load", classmethod(lambda cls, path: (None, meta)))
    monkeypatch.setattr(mc, "DINOv2Backbone", lambda path: None)
    check = mc.ModalityCheck(tmp_path / "tete.pt", checkpoint)
    assert check.checkpoint_sha256 == actual
    assert check.checkpoint_check == ("fait" if expected else "impossible : la tête ne donne pas d'empreinte")
    # Un autre checkpoint que celui de la tête est refusé.
    meta["checkpoint_sha256"] = "0" * 16
    with pytest.raises(ValueError, match="différent"):
        mc.ModalityCheck(tmp_path / "tete.pt", checkpoint)
