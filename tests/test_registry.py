"""Registre des têtes servies : fichiers présents, type d'image déclaré, seuils liés à la tête."""

from pathlib import Path

import pytest
import torch

import predict
from src.pipeline.inference import MODALITIES, THRESHOLD_POLICIES, check_head_pipeline, load_thresholds
from src.pipeline.registry import (
    DR_SCREENING_K1_WARNING,
    DR_SCREENING_WARNING,
    GLAUCOMA_WARNING,
    REGISTRY,
    SKIN_WARNING,
    by_flag,
    head_warning,
)

ROOT = Path(__file__).resolve().parents[1]


def test_predict_presets_come_from_registry():
    assert predict.DR_SCREENING == by_flag("--dr-screening").preset()
    assert predict.SKIN == by_flag("--skin").preset()


def test_flags_are_unique():
    flags = [e.flag for e in REGISTRY.values() if e.flag]
    assert len(flags) == len(set(flags))


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_registered_head_matches_its_declaration(name):
    entry = REGISTRY[name]
    if entry.status == "local" and not (ROOT / entry.head).exists():
        pytest.skip(f"{entry.head} : tête locale, non distribuée")
    assert entry.modality in MODALITIES
    assert entry.policy in THRESHOLD_POLICIES
    head = torch.load(ROOT / entry.head, map_location="cpu", weights_only=True)
    check_head_pipeline(head)
    assert (head.get("modality") or "fundus") == entry.modality
    _, verified = load_thresholds(ROOT / entry.thresholds, list(head["class_names"]), entry.policy, head=head)
    assert verified, f"{entry.thresholds} n'est pas lié à {entry.head}"


def test_glaucoma_is_a_local_demo_and_refused_clearly_without_its_files(monkeypatch, capsys, tmp_path):
    import sys

    entry = by_flag("--glaucoma")
    assert entry.status == "local" and entry.warning and "PAPILA" in entry.warning
    missing = {**predict.GLAUCOMA, "head": tmp_path / "absente.pt", "thresholds": tmp_path / "absent.json"}
    monkeypatch.setattr(predict, "GLAUCOMA", missing)
    monkeypatch.setattr(sys, "argv", ["predict.py", "x.jpg", "--glaucoma"])
    with pytest.raises(SystemExit):
        predict.main()
    assert "save_glaucoma_head.py" in capsys.readouterr().err


def test_glaucoma_excludes_the_other_presets(monkeypatch, capsys):
    import sys

    monkeypatch.setattr(sys, "argv", ["predict.py", "x.jpg", "--glaucoma", "--dr-screening"])
    with pytest.raises(SystemExit):
        predict.main()
    assert "s'excluent" in capsys.readouterr().err


def test_warning_follows_the_loaded_head_not_the_option(tmp_path, monkeypatch):
    """Audit du 15 déc. : `--head` contournait l'avertissement de `--skin` et de `--glaucoma`."""
    monkeypatch.chdir(ROOT)
    copy = tmp_path / "copie.pt"
    copy.write_bytes((ROOT / REGISTRY["skin"].head).read_bytes())
    assert head_warning(copy, "dermoscopy") == SKIN_WARNING
    other = tmp_path / "autre.pt"
    other.write_bytes(b"autre tete")
    assert head_warning(other, "dermoscopy") == SKIN_WARNING
    assert head_warning(other, "fundus") is None
    # Le dépistage servi prévient de ses fausses alertes, même chargé par `--head`.
    screening = tmp_path / "depistage.pt"
    screening.write_bytes((ROOT / REGISTRY["dr_screening"].head).read_bytes())
    assert head_warning(screening, "fundus") == DR_SCREENING_K1_WARNING and "vérifier" in DR_SCREENING_K1_WARNING
    previous = tmp_path / "depistage_green.pt"
    previous.write_bytes((ROOT / REGISTRY["dr_screening_green"].head).read_bytes())
    assert head_warning(previous, "fundus") == DR_SCREENING_WARNING and "une image" in DR_SCREENING_WARNING
    if (glaucoma := ROOT / REGISTRY["glaucoma"].head).exists():
        assert head_warning(glaucoma, "fundus") == GLAUCOMA_WARNING
