"""Seconde planche de `predict.py --explain` : où sont probablement les lésions de rétinopathie.

Régression logistique par case sur les tokens de patch de RETFound-Green (grille 28×28,
C = 1, standardisation), apprise sur les 54 images d'apprentissage d'IDRiD (licence
CC BY 4.0), cible = union des lésions (MA, HE, EX, SE). Validée le 4 décembre 2026
(plan `docs/plans/cartes_explain.md`, passage unique) : AUROC au pixel 0,859 sur IDRiD test
et 0,855 sur DDR, contre 0,657 et 0,673 pour l'occlusion. Elle montre où sont probablement
les lésions, pas ce qui fait monter le score ; probabilité par case non calibrée.

Version servie depuis le 10 décembre 2026 : la v2 (plan `docs/plans/carte_lesions_v2.md`),
apprise aussi sur 134 rétines saines d'IDRiD (cible vide). Une case n'est colorée que si sa
probabilité atteint le plancher enregistré avec le modèle (0,4725) et si la tête de dépistage
est positive. Test unique du 9 décembre : détection sur DeepDRiD 0,894 [0,874 ; 0,912] ;
localisation sur TJDR 0,821 contre 0,835 pour la v1 (écart −0,014 [−0,023 ; −0,005], limite
de −0,02 manquée de 0,003, servie avec l'accord du tuteur). Confirmée sur FDR26 le 11 décembre
(plan `docs/plans/carte_lesions_v1_v2_fdr26.md`) : détection, écart v2 − v1 +0,019
[+0,009 ; +0,028]. Une planche sans couleur ne veut pas dire que l'œil est sain.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.explainability.occlusion import overlay

LESION_MODEL = Path("heads/lesions_green_cells_v2.pt")  # servie
# v1 (4 décembre) : référence des analyses publiées, à ne pas confondre avec la carte servie.
LESION_MODEL_V1 = Path("heads/lesions_green_cells.pt")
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
        # Plancher d'affichage absolu (v2) ; absent (v1) : les 5 % les plus probables en cyan.
        self.floor = float(state["floor"]) if "floor" in state else None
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


def retina_cells(image_t: torch.Tensor, grid: int) -> np.ndarray:
    """Image préparée (3, S, S) -> cases (grid, grid) au moins à moitié dans la rétine."""
    retina = (image_t.amax(dim=0) > 0).numpy().astype(np.float32)
    step = retina.shape[0] // grid
    if step * grid != retina.shape[0]:
        raise ValueError(f"grille {grid} incompatible avec {retina.shape[0]} pixels")
    return retina.reshape(grid, step, grid, step).mean(axis=(1, 3)) >= 0.5


def coloured_cells(image_t: torch.Tensor, probabilities: np.ndarray, floor: float, show: bool) -> np.ndarray:
    """Cases de rétine dont la probabilité atteint le plancher ; aucune si `show` est faux."""
    if not show:
        return np.zeros(probabilities.shape, dtype=bool)
    return (probabilities >= floor) & retina_cells(image_t, probabilities.shape[0])


def lesion_overlay(
    image_t: torch.Tensor, probabilities: np.ndarray, floor: float | None = None, show: bool = True
) -> np.ndarray:
    """Planche (H, 2W + 4, 3) en uint8, comme l'occlusion. Sans plancher (v1) : ressortent en
    cyan les 5 % de pixels à la plus forte probabilité de lésion. Avec plancher (v2) : les cases
    de rétine dont la probabilité l'atteint, et aucune si `show` est faux (tête négative)."""
    step = image_t.shape[1] // probabilities.shape[0]
    if floor is None:
        return overlay(image_t, np.kron(probabilities, np.ones((step, step))))
    mask = np.kron(coloured_cells(image_t, probabilities, floor, show), np.ones((step, step), dtype=bool))
    image = image_t.permute(1, 2, 0).numpy().astype(np.float64)
    cyan = np.array([0.0, 1.0, 1.0])
    right = np.where(mask[..., None], 0.5 * image + 0.5 * cyan, 0.35 * image)
    board = np.concatenate([image, np.ones((image.shape[0], 4, 3)), right], axis=1)
    return (np.clip(board, 0, 1) * 255).round().astype(np.uint8)
