"""Seconde planche de `predict.py --explain` : où sont probablement les lésions de rétinopathie.

Régression logistique par case sur les tokens de patch de RETFound-Green (grille 28×28,
C = 1, standardisation), apprise sur les 54 images d'apprentissage d'IDRiD (licence
CC BY 4.0), cible = union des lésions (MA, HE, EX, SE). Validée le 4 décembre 2026
(plan `docs/plans/cartes_explain.md`, passage unique) : AUROC au pixel 0,859 sur IDRiD test
et 0,855 sur DDR, contre 0,657 et 0,673 pour l'occlusion. Elle montre où sont probablement
les lésions, pas ce qui fait monter le score ; probabilité par case non calibrée.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.explainability.occlusion import overlay

LESION_MODEL = Path("heads/lesions_green_cells.pt")
BACKBONE, MODALITY = "green", "fundus"


def save_lesion_model(path: Path, scaler, clf, grid: int, image_size: int, provenance: dict) -> None:
    """Enregistre scaler + régression (tenseurs seuls, relus avec `weights_only=True`)."""
    torch.save(
        {
            "mean": torch.as_tensor(scaler.mean_, dtype=torch.float64),
            "scale": torch.as_tensor(scaler.scale_, dtype=torch.float64),
            "coef": torch.as_tensor(clf.coef_[0], dtype=torch.float64),
            "intercept": float(clf.intercept_[0]),
            "grid": grid,
            "image_size": image_size,
            "backbone": BACKBONE,
            "modality": MODALITY,
            **provenance,
        },
        path,
    )


class LesionCells:
    def __init__(self, path: Path = LESION_MODEL):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.path = Path(path)
        self.mean, self.scale, self.coef = (state[k].numpy() for k in ("mean", "scale", "coef"))
        self.intercept = float(state["intercept"])
        self.grid, self.image_size = int(state["grid"]), int(state["image_size"])
        self.checkpoint_sha256 = state["checkpoint_sha256"]
        self.backbone, self.modality = state["backbone"], state["modality"]
        if not all(np.isfinite(a).all() for a in (self.mean, self.scale, self.coef)) or not np.isfinite(self.intercept):
            raise ValueError(f"{path} : paramètres non finis")

    def incompatibility(self, provenance: dict) -> str | None:
        """Raison pour laquelle la planche ne s'applique pas au modèle servi, ou None."""
        if provenance["backbone"] != self.backbone or provenance["modality"] != self.modality:
            return "seconde planche apprise sur RETFound-Green pour le fond d'œil seulement"
        if provenance["image_size"] != self.image_size or provenance["checkpoint_sha256"] != self.checkpoint_sha256:
            return "checkpoint ou taille d'image différents de ceux de la seconde planche"
        return None

    def probabilities(self, tokens: np.ndarray) -> np.ndarray:
        """Tokens de patch (grid², D) -> probabilité de lésion par case (grid, grid)."""
        if tokens.shape != (self.grid**2, len(self.coef)):
            raise ValueError(f"tokens {tokens.shape}, attendu {(self.grid**2, len(self.coef))}")
        z = ((tokens.astype(np.float64) - self.mean) / self.scale) @ self.coef + self.intercept
        return (1.0 / (1.0 + np.exp(-z))).reshape(self.grid, self.grid)


def lesion_overlay(image_t: torch.Tensor, probabilities: np.ndarray) -> np.ndarray:
    """Planche (H, 2W + 4, 3) en uint8, comme l'occlusion : à droite ressortent en cyan les 5 %
    de pixels à la plus forte probabilité de lésion (règle de l'enrichissement mesuré)."""
    step = image_t.shape[1] // probabilities.shape[0]
    return overlay(image_t, np.kron(probabilities, np.ones((step, step))))
