"""Registre des têtes servies : fichiers présents, type d'image déclaré, seuils liés à la tête."""

from pathlib import Path

import pytest
import torch

import predict
from src.pipeline.inference import MODALITIES, THRESHOLD_POLICIES, check_head_pipeline, load_thresholds
from src.pipeline.registry import REGISTRY, by_flag

ROOT = Path(__file__).resolve().parents[1]


def test_predict_presets_come_from_registry():
    assert predict.DR_SCREENING == by_flag("--dr-screening").preset()
    assert predict.SKIN == by_flag("--skin").preset()
    assert predict.SKIN_WARNING == REGISTRY["skin"].warning


def test_flags_are_unique():
    flags = [e.flag for e in REGISTRY.values() if e.flag]
    assert len(flags) == len(set(flags))


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_registered_head_matches_its_declaration(name):
    entry = REGISTRY[name]
    assert entry.modality in MODALITIES
    assert entry.policy in THRESHOLD_POLICIES
    head = torch.load(ROOT / entry.head, map_location="cpu", weights_only=True)
    check_head_pipeline(head)
    assert (head.get("modality") or "fundus") == entry.modality
    _, verified = load_thresholds(ROOT / entry.thresholds, list(head["class_names"]), entry.policy, head=head)
    assert verified, f"{entry.thresholds} n'est pas lié à {entry.head}"
