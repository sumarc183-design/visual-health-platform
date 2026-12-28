"""Seuil « à adresser » (rétinopathie modérée ou plus) servi à côté du seuil « toute rétinopathie ».

Décision 2 de la réponse du 23 décembre (`docs/REPONSE_DEMANDES_23_DEC.md`) : se rapprocher du critère
des produits autorisés (IDx-DR, EyeArt, Medios). Seuil fixé sur la validation EyePACS de K1 pour une
sensibilité de 0,90 sur les stades ≥ 2, la règle B du plan `docs/plans/k1_a_adresser.md` (0,129) ;
fichier écrit par `scripts/save_k1_referable.py`, lié à la tête par l'empreinte de ses poids.

Repère exploratoire, pas une preuve (bases déjà lues) : sensibilité « à adresser » 0,946 à 0,982 et
spécificité 0,70 à 0,92 sur MMRDR, Jichi et SUSTech-SYSU. Le seuil n'est pas recalé sur le site.

Règle servie : « à adresser » seulement si l'image est aussi positive pour toute rétinopathie au seuil
appliqué (servi ou du site), pour que les deux décisions ne se contredisent jamais.
"""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "visual-health/referable-threshold-v1"
FINDING = "DR"
RESULTS = (Path("results/decision_dr_screening_k1_referable.json"),)
CRITERION = "rétinopathie à adresser (modérée ou plus, stade ≥ 2)"
REFER, NO_REFER = "seuil atteint", "seuil non atteint"


class ReferableThreshold:
    """Seuil « à adresser » chargé depuis un fichier, refusé pour une autre tête que la sienne."""

    def __init__(self, path: str | Path, head_sha256: str):
        self.path = Path(path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA or data.get("finding") != FINDING:
            raise ValueError(f"{self.path} n'est pas un seuil « à adresser » ({SCHEMA})")
        if data.get("head_sha256") != head_sha256:
            raise ValueError(f"{self.path} a été fixé pour une autre tête")
        threshold = data.get("threshold")
        if isinstance(threshold, bool) or not isinstance(threshold, int | float) or not 0 <= threshold <= 1:
            raise ValueError(f"{self.path} : seuil « à adresser » invalide ({threshold!r})")
        self.threshold = float(threshold)
        self.provenance = {"file": self.path.as_posix(), "threshold": self.threshold, "criterion": CRITERION}


def find_referable(head_sha256: str, root: Path = Path(".")) -> ReferableThreshold | None:
    """Seuil « à adresser » de la tête chargée, s'il en existe un ; sinon None (rien n'est affiché)."""
    for result in RESULTS:
        path = root / result
        if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("head_sha256") == head_sha256:
            return ReferableThreshold(path, head_sha256)
    return None


def apply_referable(prediction, referable: ReferableThreshold | None) -> None:
    """Ajoute `referable` au constat DR. Rien sans seuil, sans décision, ou si le routeur doute."""
    from src.pipeline.serving import maps_hidden

    if referable is None or FINDING not in prediction.findings or maps_hidden(prediction):
        return
    finding = prediction.findings[FINDING]
    if finding["decision"] is None:
        return
    refer = finding["decision"] == "positif" and finding["probability"] >= referable.threshold
    effective = max(referable.threshold, finding["threshold"])
    finding["referable"] = {
        "criterion": CRITERION,
        "nominal_threshold": referable.threshold,
        "threshold": effective,
        "threshold_source": finding.get("threshold_source", "model") if effective > referable.threshold else "EyePACS",
        "decision": REFER if refer else NO_REFER,
        "exploratory": True,
    }
