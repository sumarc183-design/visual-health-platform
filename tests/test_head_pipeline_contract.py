"""Constat F3 (audit du 20 nov. 2026) : transformation et modalité peau dans le contrat."""

import copy
from pathlib import Path

import pytest
import torch

from src.data.isic_dataset import SKIN_TRANSFORM
from src.models.classifier_head import contracts_match, head_contract
from src.pipeline.inference import check_head_pipeline, load_thresholds

ROOT = Path(__file__).resolve().parents[1]
PANDERM = ROOT / "heads/isic2019_panderm_head.pt"
THRESHOLDS = ROOT / "results/decision_isic2019_panderm.json"


@pytest.fixture(scope="module")
def panderm():
    return torch.load(PANDERM, map_location="cpu", weights_only=True)


def test_served_heads_pass_the_pipeline_check(panderm):
    assert check_head_pipeline(panderm) == []
    dinov2 = torch.load(ROOT / "heads/isic2019_dinov2b_head.pt", map_location="cpu", weights_only=True)
    assert len(check_head_pipeline(dinov2)) == 1  # historique : avertissement, pas de refus
    green = torch.load(ROOT / "heads/dr_screening_green_head.pt", map_location="cpu", weights_only=True)
    assert check_head_pipeline(green) == []


@pytest.mark.parametrize(
    "change",
    [
        {"transform": "short288-bicubic/center256/imagenet-v1"},
        {"modality": "fundus"},
        {"modality": "photo"},
        {"preprocess": "crop-mask"},
    ],
)
def test_incompatible_skin_head_is_refused_before_thresholds(panderm, change):
    altered = copy.deepcopy(panderm)
    altered.update(change)
    with pytest.raises(ValueError):
        check_head_pipeline(altered)


def test_fundus_head_with_a_skin_transform_is_refused():
    with pytest.raises(ValueError):
        check_head_pipeline({"modality": "fundus", "preprocess": "crop-mask", "transform": SKIN_TRANSFORM})


def test_contract_records_modality_and_transform(panderm):
    contract = head_contract(panderm)
    assert contract["modality"] == "dermoscopy" and contract["transform"] == SKIN_TRANSFORM
    assert head_contract({"image_size": 224, "class_names": ["DR"]})["modality"] == "fundus"


def test_new_threshold_files_bind_modality_and_transform(panderm):
    current = head_contract(panderm)
    assert contracts_match(dict(current), current)
    other = copy.deepcopy(panderm)
    other["transform"] = "autre"
    assert not contracts_match(dict(current), head_contract(other))
    historical = {k: v for k, v in current.items() if k not in ("modality", "transform")}
    assert contracts_match(historical, current)  # fichier antérieur : champs non comparés
    assert not contracts_match(None, current)


def test_archived_panderm_thresholds_still_load(panderm):
    thresholds, verified = load_thresholds(THRESHOLDS, panderm["class_names"], "sensitivity", head=panderm)
    assert verified and thresholds["MEL"] is not None
