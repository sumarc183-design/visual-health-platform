"""Zone « à revoir » autour du seuil du mélanome (`predict.py --skin --review-band`).

Plan `docs/plans/score_de_confiance.md`, validé par le tuteur le 26 novembre 2026 ; passage
unique (`results/confidence_band.json`). Un score de mélanome dont la distance au seuil,
|logit(score) − logit(seuil)|, est inférieure à la largeur choisie sur la validation ISIC 2019
(10 % des images) est signalé « à revoir ». Sur MILK10k (externe), 6,4 % des lésions sont
signalées ; hors de cette zone, sensibilité 0,829 contre 0,802 et spécificité 0,863 contre
0,843. La zone n'a pas été retenue pour la rétinopathie (critère non atteint).

N'avertit que : la décision affichée ne change pas et rien n'est bloqué.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from src.models.classifier_head import head_sha256
from src.models.embedding_cache import file_fingerprint

RESULT = Path("results/confidence_band.json")
CLASS = "MEL"
MAIN = "0.10"
EPS = 1e-7
MESSAGE = (
    "Mélanome : score proche du seuil, à revoir par un professionnel. La décision affichée ne "
    "change pas (zone « à revoir » mesurée sur MILK10k : 6 % des lésions)."
)


def _logit(p: float) -> float:
    p = min(max(float(p), EPS), 1 - EPS)
    return math.log(p / (1 - p))


@dataclass
class ReviewBand:
    threshold: float
    width: float
    provenance: dict

    def check(self, probability: float) -> dict:
        distance = abs(_logit(probability) - _logit(self.threshold))
        return {
            "class": CLASS,
            "distance_logit": distance,
            "width_logit": self.width,
            "to_review": bool(distance < self.width),
        }


def load_review_band(head_path: Path, thresholds_path: Path, result: Path = RESULT) -> ReviewBand:
    """Largeur de la zone, acceptée seulement pour la tête et le seuil qui l'ont produite."""
    report = json.loads(Path(result).read_text(encoding="utf-8"))
    skin = report["skin"]
    if not skin.get("criterion_met"):
        raise ValueError("zone « à revoir » : critère du plan non atteint pour la peau")
    state = torch.load(head_path, map_location="cpu", weights_only=True)["state_dict"]
    if head_sha256(state) != skin["head_sha256"]:
        raise ValueError(f"zone « à revoir » : largeur calculée pour une autre tête que {head_path}")
    decision = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
    threshold = decision["classes"][CLASS]["threshold_sensitivity"]["threshold"]
    if threshold != skin["threshold"]:
        raise ValueError(f"zone « à revoir » : seuil du mélanome différent de celui du calcul ({thresholds_path})")
    width = float(skin["widths_logit"][MAIN])
    return ReviewBand(
        float(threshold),
        width,
        {
            "result": str(result),
            "result_sha256": file_fingerprint(result),
            "class": CLASS,
            "fraction_validation": float(MAIN),
            "width_logit": width,
        },
    )
