"""Décision par patient à partir des deux yeux (`predict.py --dr-screening --patient-eyes`).

Règle B du plan `docs/plans/depistage_par_patient.md`, validée par le tuteur le 26 novembre
2026 comme option désactivée par défaut : moyenne des scores de rétinopathie des images de
chaque œil, maximum des deux yeux, puis seuil choisi au niveau patient sur la validation
EyePACS (`results/dr_screening_patient.json`, `threshold_B_patient`).

Mesuré le 25 novembre : sur DeepDRiD (500 patients), sensibilité 0,917 [0,886 ; 0,944] et
spécificité 0,577 [0,500 ; 0,653], contre 0,239 pour la décision par image agrégée ; sur
Messidor-2 (874 patients), sensibilité 0,813 [0,779 ; 0,850], borne basse sous 0,80. La règle
a été mesurée sur des patients avec les deux yeux.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from src.models.classifier_head import head_sha256
from src.models.embedding_cache import file_fingerprint

RESULT = Path("results/dr_screening_patient.json")
EYES = {"G": "œil gauche", "D": "œil droit"}
RULE = "B : moyenne des images de chaque œil, maximum des deux yeux, seuil choisi par patient (EyePACS)"
NOTE = (
    "Décision par patient (option) : sensibilité de la règle B de 0,917 sur DeepDRiD (IC à 95 % de "
    "0,886 à 0,944) et de 0,813 sur Messidor-2 (de 0,779 à 0,850). La décision par image reste affichée ci-dessus."
)
ONE_EYE = "Un seul œil exploitable : la règle a été mesurée avec les deux yeux."
FLAGGED = (
    "Une image de l'œil qui décide est signalée par le contrôle du type d'image : décision suspendue, "
    "vérifier cette image avant de conclure."
)


@dataclass
class PatientRule:
    threshold: float
    provenance: dict

    def decide(self, eyes: list[str], probabilities: list[float | None], flagged: list[bool] | None = None) -> dict:
        """`eyes[i]` (« G » ou « D ») et score de rétinopathie de l'image i (None : image refusée).

        `flagged[i]` : l'image i est signalée par le contrôle du type d'image (routeur en désaccord).
        Si l'œil qui décide en contient une, la décision est suspendue (audit du 18 déc.)."""
        flagged = [False] * len(eyes) if flagged is None else flagged
        if not len(eyes) == len(probabilities) == len(flagged):
            raise ValueError("un œil (G ou D) par image")
        by_eye: dict[str, list[float]] = defaultdict(list)
        flagged_eyes: set[str] = set()
        for eye, p, odd in zip(eyes, probabilities, flagged, strict=True):
            if eye not in EYES:
                raise ValueError(f"œil inconnu : {eye} (G ou D)")
            if p is not None:
                by_eye[eye].append(float(p))
                if odd:
                    flagged_eyes.add(eye)
        detail = {
            eye: {"images": len(ps), "score": sum(ps) / len(ps), "flagged": eye in flagged_eyes}
            for eye, ps in sorted(by_eye.items())
        }
        warnings = [NOTE]
        score = max((e["score"] for e in detail.values()), default=None)
        decisive = None if score is None else max(detail, key=lambda e: detail[e]["score"])
        refer = None if score is None else bool(score >= self.threshold)
        if score is None:
            warnings.append("Aucune image exploitable : pas de décision.")
        elif len(detail) == 1:
            warnings.append(ONE_EYE)
        if decisive is not None and detail[decisive]["flagged"]:
            refer = None
            warnings.append(FLAGGED)
        return {
            "rule": RULE,
            "threshold": self.threshold,
            "eyes": detail,
            "usable_eyes": len(detail),
            "flagged_images": int(sum(bool(f) and p is not None for f, p in zip(flagged, probabilities, strict=True))),
            "decisive_eye": decisive,
            "score": score,
            "refer": refer,
            "warnings": warnings,
        }


def load_patient_rule(head_path: Path, thresholds_path: Path, result: Path = RESULT) -> PatientRule:
    """Seuil de la règle B, accepté seulement pour la tête et les seuils qui l'ont produit."""
    report = json.loads(Path(result).read_text(encoding="utf-8"))
    served = report["served_head"]
    state = torch.load(head_path, map_location="cpu", weights_only=True)["state_dict"]
    if head_sha256(state) != served["head_sha256"]:
        raise ValueError(f"décision par patient : seuil calculé pour une autre tête que {head_path}")
    if file_fingerprint(thresholds_path) != served["thresholds_fingerprint"]:
        raise ValueError(f"décision par patient : seuils par image différents de ceux du calcul ({thresholds_path})")
    threshold = float(report["threshold_B_patient"])
    return PatientRule(
        threshold,
        {
            "result": str(result),
            "result_sha256": file_fingerprint(result),
            "threshold_B_patient": threshold,
            "rule": RULE,
        },
    )
