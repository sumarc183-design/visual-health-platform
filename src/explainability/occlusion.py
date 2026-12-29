"""Sensibilité à l'occlusion : ce que le modèle perd quand on cache une zone.

Contrôle de Grad-CAM, qui sur RETFound (ViT MAE) s'allume surtout sur le
fond noir et les bords : effet des tokens « artefacts » de forte norme des
ViT, ou vrai raccourci (forme du masque, caméra) ? L'occlusion ne passe pas
par les gradients ni par les activations internes : elle masque un carré de
l'image et mesure directement la chute du logit de la classe. Si cacher la
lésion fait chuter le logit, le modèle s'en sert ; si c'est cacher le fond,
il prend un raccourci.

Logit plutôt que probabilité : à p = 1,00 la sigmoïde est saturée et une
occlusion, même décisive, ne la ferait presque pas bouger.

Le carré est rempli avec la moyenne ImageNet (gris, 0 après normalisation),
pas en noir : du noir sur le fond noir ne changerait rien, et un raccourci
fondé sur la forme du masque passerait inaperçu.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.models.retfound_backbone import IMAGENET_MEAN

FILL = IMAGENET_MEAN.view(3, 1, 1)


class AnalysisCancelled(RuntimeError):
    """Calcul arrêté à la demande de l'utilisateur (bouton « Ignorer cette analyse » de la démo)."""


def fundus_mask(image_t: torch.Tensor, dark: float = 0.06, bright: float = 0.94) -> torch.Tensor:
    """(3, H, W) dans [0, 1] -> masque booléen (H, W) du champ rétinien.

    Hors champ = quasi noir (marges) ou quasi blanc (bandes de remplissage de
    certaines images ODIR), sur tous les canaux."""
    is_dark = image_t.max(dim=0).values < dark
    is_bright = image_t.min(dim=0).values > bright
    return ~(is_dark | is_bright)


@torch.no_grad()
def class_logit(
    model: nn.Module, images: torch.Tensor, class_idx: int, batch_size: int = 32, should_stop=None
) -> torch.Tensor:
    """Logits d'une classe, lot par lot. `should_stop()` vrai avant un lot : `AnalysisCancelled`."""
    logits = []
    for i in range(0, len(images), batch_size):
        if should_stop is not None and should_stop():
            raise AnalysisCancelled("analyse arrêtée")
        logits.append(model(images[i : i + batch_size])[:, class_idx])
    return torch.cat(logits)


@torch.no_grad()
def occlusion_map(
    model: nn.Module,
    image_t: torch.Tensor,
    class_idx: int,
    patch: int = 32,
    stride: int = 16,
    batch_size: int = 32,
    should_stop=None,
) -> tuple[np.ndarray, float]:
    """Carte (H, W) de la chute moyenne du logit quand chaque pixel est caché,
    et le logit d'origine. Positif = zone utile à la prédiction. `should_stop` : voir
    `class_logit` (vérifié avant chaque lot d'images masquées)."""
    device = next(model.parameters()).device
    _, H, W = image_t.shape
    image_t = image_t.to(device)
    fill = FILL.to(device)
    positions = [(y, x) for y in range(0, H - patch + 1, stride) for x in range(0, W - patch + 1, stride)]

    occluded = image_t.repeat(len(positions), 1, 1, 1)
    for n, (y, x) in enumerate(positions):
        occluded[n, :, y : y + patch, x : x + patch] = fill
    base = class_logit(model, image_t[None], class_idx).item()
    drops = base - class_logit(model, occluded, class_idx, batch_size, should_stop).cpu().numpy()

    heat, count = np.zeros((H, W)), np.zeros((H, W))
    for drop, (y, x) in zip(drops, positions, strict=True):
        heat[y : y + patch, x : x + patch] += drop
        count[y : y + patch, x : x + patch] += 1
    return heat / np.maximum(count, 1), base


@torch.no_grad()
def background_test(model: nn.Module, image_t: torch.Tensor, class_idx: int, mask: torch.Tensor | None = None) -> dict:
    """Logit d'origine, logit avec tout le hors-champ remplacé par du gris,
    et part de l'image hors champ. Une forte chute = raccourci sur le fond.

    `mask` : champ rétinien connu (masque commun de crop-mask). Sinon, estimé
    par seuillage (fundus_mask), qui compte aussi comme « hors champ » les
    zones très sombres de la rétine."""
    device = next(model.parameters()).device
    image_t = image_t.to(device)
    outside = ~(mask.to(device) if mask is not None else fundus_mask(image_t))
    grayed = torch.where(outside, FILL.to(device), image_t)
    base, gray = class_logit(model, torch.stack([image_t, grayed]), class_idx).tolist()
    return {"logit": base, "logit_fond_gris": gray, "part_hors_champ": float(outside.float().mean())}


def outside_share(heat: np.ndarray, mask: np.ndarray) -> float:
    """Part de l'effet positif de l'occlusion qui tombe hors du champ rétinien."""
    positive = np.clip(heat, 0, None)
    total = positive.sum()
    return float(positive[~mask].sum() / total) if total > 0 else float("nan")


TOP_FRACTION = 0.05  # même part de pixels que la mesure IDRiD (enrichissement à 5 %)


def top_pixels(heat: np.ndarray, fraction: float = TOP_FRACTION) -> np.ndarray:
    """Masque d'au plus floor(fraction × nombre de pixels) pixels, parmi les scores
    strictement positifs, du plus fort au plus faible (constat F6 de l'audit du 20 nov.
    2026). Les ex aequo sont départagés par l'ordre de lecture (ligne puis colonne) :
    une carte constante ou un plateau ne colore jamais plus que le budget annoncé."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction {fraction} hors de [0, 1]")
    flat = np.asarray(heat).ravel()
    top = np.zeros(flat.size, dtype=bool)
    budget = int(np.floor(fraction * flat.size))
    positive = np.flatnonzero(flat > 0)
    if budget and positive.size:
        top[positive[np.argsort(-flat[positive], kind="stable")][:budget]] = True
    return top.reshape(np.shape(heat))


def overlay(image_t: torch.Tensor, heat: np.ndarray, fraction: float = TOP_FRACTION) -> np.ndarray:
    """Planche (H, 2W + 4, 3) en uint8 : à gauche l'image, à droite la même image assombrie
    où ressortent en cyan les `fraction` de pixels au plus fort score d'occlusion (zones
    dont le masquage fait le plus baisser le score). Seuls les scores positifs comptent :
    une carte sans score positif laisse l'image de droite entièrement assombrie."""
    image = image_t.permute(1, 2, 0).numpy().astype(np.float64)
    top = top_pixels(heat, fraction)
    cyan = np.array([0.0, 1.0, 1.0])
    right = np.where(top[..., None], 0.5 * image + 0.5 * cyan, 0.35 * image)
    gap = np.ones((image.shape[0], 4, 3))
    board = np.concatenate([image, gap, right], axis=1)
    return (np.clip(board, 0, 1) * 255).round().astype(np.uint8)
