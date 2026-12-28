"""Décision par patient à partir des deux yeux (`predict.py --dr-screening --patient-eyes`).

Règle B du plan `docs/plans/depistage_par_patient.md`, validée par le tuteur le 26 novembre
2026 comme option désactivée par défaut : moyenne des scores de rétinopathie des images de
chaque œil, maximum des deux yeux, puis seuil choisi au niveau patient sur la validation
EyePACS (`results/dr_screening_patient.json`, `threshold_B_patient`).

La règle a été mesurée avec les deux yeux, séparément pour V et K1.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

RESULT = Path("results/dr_screening_patient.json")
RESULT_K1 = Path("results/dr_screening_patient_k1.json")  # plan docs/plans/k1_par_patient.md
EYES = {"G": "œil gauche", "D": "œil droit"}
RULE = "B : moyenne des images de chaque œil, maximum des deux yeux, seuil choisi par patient (EyePACS)"
NOTE = "Dépistage de toute rétinopathie. Le critère de stade ≥ 2 par patient n’est pas évalué."
ONE_EYE = "Un seul œil exploitable. Décision suspendue en attendant les deux yeux."
FLAGGED = "Type d’image à vérifier. Décision suspendue jusqu’au retrait ou au remplacement de l’image signalée."
UNAVAILABLE = "décision par patient pas encore mesurée ou rapport absent pour ce modèle"


class PatientRuleUnavailable(ValueError):
    """La règle B n'a pas de seuil mesuré pour la tête chargée (passage à K1, 27 déc. 2026)."""


def checked_probability(value, label):
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
        raise ValueError(f"{label} invalide, nombre fini entre 0 et 1 attendu")
    return float(value)


@dataclass(frozen=True)
class PatientRule:
    threshold: float
    provenance: dict

    def __post_init__(self):
        checked_probability(self.threshold, "seuil patient")

    def decide(self, eyes: list[str], probabilities: list[float | None], flagged: list[bool] | None = None) -> dict:
        """`eyes[i]` (« G » ou « D ») et score de rétinopathie de l'image i (None : image refusée).

        `flagged[i]` : l'image i est signalée par le contrôle du type d'image (routeur en désaccord).
        Suspendre si une image signalée contribue au calcul ou si un œil manque."""
        flagged = [False] * len(eyes) if flagged is None else flagged
        if not len(eyes) == len(probabilities) == len(flagged):
            raise ValueError("un œil (G ou D) par image")
        by_eye: dict[str, list[float]] = defaultdict(list)
        flagged_eyes: set[str] = set()
        for eye, p, odd in zip(eyes, probabilities, flagged, strict=True):
            if eye not in EYES:
                raise ValueError(f"œil inconnu : {eye} (G ou D)")
            if p is not None:
                by_eye[eye].append(checked_probability(p, "score patient"))
                if odd:
                    flagged_eyes.add(eye)
        detail = {
            eye: {"images": len(ps), "score": sum(ps) / len(ps), "flagged": eye in flagged_eyes}
            for eye, ps in sorted(by_eye.items())
        }
        warnings = [NOTE]
        score = max((e["score"] for e in detail.values()), default=None)
        maxima = [eye for eye, info in detail.items() if info["score"] == score]
        decisive = maxima[0] if len(maxima) == 1 else None
        refer = None if score is None else bool(score >= self.threshold)
        if score is None:
            warnings.append("Aucune image exploitable : pas de décision.")
        elif len(detail) == 1:
            warnings.append(ONE_EYE)
            refer = None
        if flagged_eyes:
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
            "criterion": "toute rétinopathie (grade ≥ 1)",
            "decision": None if refer is None else ("positif" if refer else "négatif"),
            "refer": refer,  # compatibilité avec les lecteurs v3, dépistage de toute rétinopathie
            "warnings": warnings,
        }


def load_patient_rule(head_path: Path, thresholds_path: Path, result: Path | None = None, root: Path = Path(".")):
    """Seuil de la règle B, accepté seulement pour la tête et les seuils qui l'ont produit, et pour K1
    seulement si sa mesure (`RESULT_K1`) existe et atteint les critères du plan. `result` : un seul
    fichier à lire ; sinon `RESULT` puis `RESULT_K1` sous `root`."""
    import torch  # import local : la démo importe ce module sans charger torch

    from src.models.classifier_head import head_sha256
    from src.models.embedding_cache import file_fingerprint

    loaded = head_sha256(torch.load(head_path, map_location="cpu", weights_only=True)["state_dict"])
    for path in [Path(result)] if result is not None else [root / RESULT, root / RESULT_K1]:
        if not path.exists():
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise PatientRuleUnavailable(f"rapport patient illisible ({path})") from error
        served = report.get("served_head") if isinstance(report, dict) else None
        if not isinstance(served, dict) or not isinstance(served.get("head_sha256"), str):
            raise PatientRuleUnavailable(f"rapport patient invalide ({path})")
        if served["head_sha256"] != loaded:
            continue
        if report.get("criteria_met") is not True:
            raise PatientRuleUnavailable(f"décision par patient mesurée pour ce modèle, critères non atteints ({path})")
        if file_fingerprint(thresholds_path) != served.get("thresholds_fingerprint"):
            raise PatientRuleUnavailable(
                f"décision par patient : seuils par image différents de ceux du calcul ({thresholds_path})"
            )
        try:
            threshold = checked_probability(report.get("threshold_B_patient"), "seuil patient")
        except ValueError as error:
            raise PatientRuleUnavailable(f"{path} — {error}") from error
        return PatientRule(
            threshold,
            {
                "result": str(path),
                "result_sha256": file_fingerprint(path),
                "threshold_B_patient": threshold,
                "rule": RULE,
            },
        )
    raise PatientRuleUnavailable(UNAVAILABLE)
