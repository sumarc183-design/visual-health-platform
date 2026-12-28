"""Réseau classique K1 servi comme les autres modèles : ConvNeXt-Tiny réentraîné en entier
(`scripts/modele_classique.py`), coupé avant sa dernière couche.

Le corps (poids hors du dépôt, `third_party/k1/`) donne les 768 valeurs normalisées qui précèdent
la sortie ; la dernière couche est une tête `MultiLabelHead` suivie par Git (`scripts/save_k1_head.py`),
liée à ses seuils comme les autres têtes. Corps puis tête redonnent exactement la sortie de K1.
"""

from __future__ import annotations

from pathlib import Path

import timm
import torch
import torch.nn as nn

from .retfound_backbone import IMAGENET_MEAN, IMAGENET_STD

K1_ARCHITECTURE = "convnext_tiny.fb_in22k_ft_in1k"
K1_IMAGE_SIZE = 392


def load_k1_artifact(checkpoint_path: str | Path) -> dict:
    """Fichier écrit par `scripts/modele_classique.py` : architecture, recette et poids (`net.` en préfixe)."""
    artifact = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if artifact.get("architecture") != K1_ARCHITECTURE or artifact.get("image_size") != K1_IMAGE_SIZE:
        raise ValueError(f"{checkpoint_path} : pas le réseau classique K1 ({K1_ARCHITECTURE}, {K1_IMAGE_SIZE} px)")
    return artifact


class ConvNeXtBackbone(nn.Module):
    """Corps figé de K1 : image normalisée ImageNet -> 768 valeurs (pooling et LayerNorm compris)."""

    embedding_dim = 768
    input_mean = IMAGENET_MEAN
    input_std = IMAGENET_STD

    def __init__(self, checkpoint_path: str | Path, img_size: int = K1_IMAGE_SIZE):
        super().__init__()
        if img_size != K1_IMAGE_SIZE:
            raise ValueError(f"K1 a été appris en {K1_IMAGE_SIZE} px, pas en {img_size}")
        artifact = load_k1_artifact(checkpoint_path)
        self.backbone = timm.create_model(K1_ARCHITECTURE, pretrained=False, num_classes=1)
        state = {k.removeprefix("net."): v for k, v in artifact["state_dict"].items() if k.startswith("net.")}
        self.backbone.load_state_dict(state, strict=True)
        self.backbone.head.fc = nn.Identity()  # la dernière couche est la tête servie
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)  # toujours figé

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
