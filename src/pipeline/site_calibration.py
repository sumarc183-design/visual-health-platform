"""Recalage des probabilités du dépistage sur un site (Platt), appris sur ses patients annotés.

Mesuré par `scripts/recalibration_site.py` (plan `docs/plans/recalibration_site.md`) et sur Jichi
(`docs/plans/jichi.md`) : ECE ≤ 0,05 après recalage sur DeepDRiD, IDRiD et Jichi, pas sur
Messidor-2 (0,075). Sur Jichi, la médiane des tirages passe sous 0,05 dès 50 patients ; il en faut 200 pour
que 91 % des tirages y soient. D'où le minimum et la recommandation ci-dessous.

Le recalage ne change que la probabilité affichée : les décisions restent celles du seuil servi.
Il ne vaut que pour le site, les appareils et la tête sur lesquels il a été appris.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SCHEMA = "visual-health/site-calibration-v1"
FINDING = "DR"
MIN_PATIENTS, ADVISED_PATIENTS = 50, 200


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def fit(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Paramètres de sigmoïde(a · logit(p) + b), comme `scripts/recalibration_site.py`."""
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) != 2:
        raise ValueError("il faut des images avec et sans rétinopathie pour recaler")
    model = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
    return {"a": float(model.coef_[0, 0]), "b": float(model.intercept_[0])}


def check_params(a: float, b: float) -> tuple[float, float]:
    """Paramètres finis et pente positive, sinon le recalage inverserait l'ordre des scores. Partagé par
    l'écriture (`scripts/recaler_site.py`) et la lecture (`SiteCalibration`)."""
    a, b = float(a), float(b)
    if not (np.isfinite(a) and np.isfinite(b) and a > 0):
        raise ValueError(f"paramètres de recalage invalides (a = {a:.3f}, b = {b:.3f}) : pente positive attendue")
    return a, b


class SiteCalibration:
    """Recalage chargé depuis un fichier, refusé pour une autre tête que la sienne."""

    def __init__(self, path: str | Path, head_sha256: str):
        self.path = Path(path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA or data.get("finding") != FINDING:
            raise ValueError(f"{self.path} n'est pas un recalage de site ({SCHEMA}, {FINDING})")
        if data.get("head_sha256") != head_sha256:
            raise ValueError(f"{self.path} a été appris pour une autre tête : recaler avec la tête chargée")
        try:
            a, b = check_params(data["a"], data["b"])
        except ValueError as error:
            raise ValueError(f"{self.path} : {error}") from None
        self.a, self.b, self.site = a, b, data.get("site")
        self.patients = int(data["patients"])

    def __call__(self, p: float) -> float:
        return float(1 / (1 + np.exp(-(self.a * logit(p) + self.b))))
