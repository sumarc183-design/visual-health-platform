"""Avertissement « visibilité réduite, à vérifier » pour les fonds d'œil (`predict.py --quality-warning`).

Détecteur appris le 10 novembre 2026 sur les notes d'experts de DeepDRiD (DINOv2-B figé +
régression logistique, `results/quality_deepdrid_detector.npz`), seuil 0,989 fixé sur la
validation DeepDRiD (`results/quality_deepdrid_threshold.json`). Validé le 20 novembre sur
DDR, base indépendante, pour les images non gradables : AUROC 0,803 [0,787 ; 0,820],
67 % signalées, 17 % de fausses alertes (44 % sur les rétinopathies proliférantes ;
`results/quality_ddr_validation.json`). Non validé pour les défauts légers.

Préparation identique à celle du détecteur (`scripts/quality_learned_detector.py`) :
recadrage sur la rétine à 512 px (`crop_mask`), réduction à 224 px par moyenne (INTER_AREA),
normalisation ImageNet. L'avertissement ne bloque jamais et ne modifie pas le résultat :
sur DeepDRiD, le dépistage n'est pas moins bon sur les images signalées.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src.data.fundus_preprocess import crop_mask
from src.models.embedding_cache import file_fingerprint
from src.models.retfound_backbone import IMAGENET_MEAN, IMAGENET_STD
from src.models.timm_backbones import DINOV2_IMAGE_SIZE, DINOv2Backbone

DETECTOR = Path("results/quality_deepdrid_detector.npz")
DETECTOR_SHA256 = "950776ad28b4342c"  # fichier validé sur DDR (results/quality_ddr_validation.json)
CHECKPOINT_SHA256 = "ba7954cb2db99604"  # DINOv2-B des embeddings DeepDRiD du détecteur
THRESHOLD = 0.989
RETINA_SIZE = 512
TRANSFORM = "crop-mask-512/area-224/imagenet"
MESSAGE = (
    "Visibilité réduite sur cette photo, à vérifier (détecteur appris sur DeepDRiD). La gêne "
    "peut venir de la prise de vue ou de l'œil lui-même (lésion, opacité), surtout en cas de "
    "rétinopathie sévère. Environ une image signalée sur quatre est jugée non gradable : "
    "vérifiez l'image ou reprenez la photo si possible. Le résultat ci-dessous reste affiché ; "
    "il n'est pas démontré moins fiable sur ces images."
)


@dataclass
class QualityOpinion:
    score: float
    flagged: bool

    def to_dict(self) -> dict:
        return {"detector": "deepdrid-dinov2b", "score": self.score, "threshold": THRESHOLD, "flagged": self.flagged}


def retina_tensor(image_path: str | Path) -> torch.Tensor:
    """Image (3, 224, 224) dans [0, 1], préparée comme pour l'apprentissage du détecteur."""
    with Image.open(image_path) as im:
        retina = crop_mask(im.convert("RGB"), RETINA_SIZE)
    small = cv2.resize(retina, (DINOV2_IMAGE_SIZE, DINOV2_IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(small).permute(2, 0, 1).float() / 255.0


class QualityDetector:
    """Régression logistique archivée du 10 novembre, appliquée telle quelle à des embeddings
    DINOv2-B. Seule implémentation du détecteur : `predict.py` et les scripts de validation DDR
    l'utilisent tous les deux."""

    def __init__(self, path: str | Path = DETECTOR):
        with np.load(path) as z:
            self.coef = z["coef"].astype(np.float64)[0]
            self.intercept = float(z["intercept"][0])
            self.mean = z["scaler_mean"].astype(np.float64)
            self.scale = z["scaler_scale"].astype(np.float64)
            self.val_scores = z["val_scores"] if "val_scores" in z.files else None

    def __call__(self, X: np.ndarray) -> np.ndarray:
        z = ((np.asarray(X, dtype=np.float64) - self.mean) / self.scale) @ self.coef + self.intercept
        return 1 / (1 + np.exp(-z))


class QualityWarning:
    """Charge le détecteur archivé et vérifie qu'il va avec le checkpoint DINOv2-B."""

    def __init__(self, checkpoint: str | Path, detector: str | Path = DETECTOR, backbone=None):
        if not Path(detector).is_file():
            raise FileNotFoundError(
                f"détecteur de qualité absent ({detector}) : fichier local, non versionné (il contient des "
                "scores par image). Le placer à cet emplacement ; son empreinte est vérifiée au chargement "
                "(voir docs/guide/prediction.md)."
            )
        if file_fingerprint(detector) != DETECTOR_SHA256:
            raise ValueError(f"détecteur de qualité différent de celui validé sur DDR ({detector})")
        if file_fingerprint(checkpoint) != CHECKPOINT_SHA256:
            raise ValueError(f"checkpoint DINOv2 différent de celui du détecteur de qualité ({checkpoint})")
        self.detector = QualityDetector(detector)
        self.backbone = backbone if backbone is not None else DINOv2Backbone(checkpoint)
        self.provenance = {
            "detector": str(detector),
            "detector_sha256": DETECTOR_SHA256,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "threshold": THRESHOLD,
            "transform": TRANSFORM,
        }

    def score_embeddings(self, X: np.ndarray) -> np.ndarray:
        return self.detector(X)

    @torch.no_grad()
    def embed(self, image_path: str | Path) -> np.ndarray:
        x = retina_tensor(image_path).unsqueeze(0)
        return self.backbone((x - IMAGENET_MEAN) / IMAGENET_STD).numpy()

    def __call__(self, image_path: str | Path) -> QualityOpinion:
        score = float(self.score_embeddings(self.embed(image_path))[0])
        if not np.isfinite(score):
            raise ValueError("détecteur de qualité : score non fini")
        return QualityOpinion(score, score >= THRESHOLD)
