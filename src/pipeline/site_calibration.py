"""Recalage du dépistage sur un site, appris sur ses patients annotés : probabilité (Platt) et seuil.

Mesuré pour Green par `scripts/recalibration_site.py` (plan `docs/plans/recalibration_site.md`) et sur Jichi
(`docs/plans/jichi.md`) : ECE ≤ 0,05 après recalage sur DeepDRiD, IDRiD et Jichi, pas sur
Messidor-2 (0,075). Sur Jichi, la médiane des tirages passe sous 0,05 dès 50 patients ; il en faut 200 pour
que 91 % des tirages y soient. D'où le minimum et la recommandation ci-dessous.

Seuil du site (schéma v3) : choisi sur les images annotées du site pour une sensibilité de 0,90, la
règle mesurée au Paraguay (`docs/plans/k1_paraguay_seuil_local.md`). Seuil recalé sur une moitié et
mesuré sur l'autre : K1 3,2 fausses alertes pour 100 images (V : 13,6), à sensibilité 0,898 ; au
seuil fixé d'avance, K1 en faisait 21,7 sur toute la base. Sur les mêmes 719 images, il manque 37 cas
au lieu de 6 (sensibilité 0,898 contre 0,983) : depuis le 30 décembre 2026, le seuil recommandé reste
celui fixé d'avance, et un seuil du site ne sert qu'à la demande du site. Tirages de 100 images : 84,5 % tiennent
une sensibilité d'au moins 0,85 ; 90 % avec 200 images. D'où le minimum et la recommandation
ci-dessous. Ce n'est pas une preuve : base déjà lue.

Le recalage ne vaut que pour le site, les appareils et la tête sur lesquels il a été appris. Un fichier
v1 ne change que la probabilité affichée. Un seuil v3 exige une évaluation indépendante renseignée.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SCHEMA_V1 = "visual-health/site-calibration-v1"
SCHEMA = "visual-health/site-calibration-v3"
FINDING = "DR"
MIN_PATIENTS, ADVISED_PATIENTS = 50, 200
THRESHOLD_TARGET = 0.90
MIN_THRESHOLD_IMAGES, ADVISED_THRESHOLD_IMAGES = 100, 200
SITE_PATIENT_NOTE = (
    "Images décidées au seuil du site ; décision par patient au seuil de sa règle, non recalé sur le site."
)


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
    if any(isinstance(v, bool) or not isinstance(v, int | float) for v in (a, b)):
        raise ValueError("paramètres de recalage invalides")
    a, b = float(a), float(b)
    if not (np.isfinite(a) and np.isfinite(b) and a > 0):
        raise ValueError(f"paramètres de recalage invalides (a = {a:.3f}, b = {b:.3f}) : pente positive attendue")
    return a, b


def site_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Seuil (score brut >= seuil -> positif) qui tient une sensibilité de 0,90 sur les images du site."""
    from src.eval.decision import choose_threshold

    threshold = choose_threshold(
        np.asarray(y, dtype=int), np.asarray(p, dtype=np.float64), "sensitivity", THRESHOLD_TARGET
    )
    return check_threshold(threshold)


def check_threshold(threshold) -> float:
    """Seuil fini dans [0, 1], sinon refusé (une valeur NaN rendrait toute image négative)."""
    if isinstance(threshold, bool) or not isinstance(threshold, int | float) or not 0 <= threshold <= 1:
        raise ValueError(f"seuil du site invalide ({threshold!r}) : valeur dans [0, 1] attendue")
    return float(threshold)


def check_validation(data):
    """Contrôles structurels. Les objectifs de l’étude appartiennent au site."""
    proof = data.get("validation")
    if not isinstance(proof, dict):
        raise ValueError("validation séparée du seuil absente")
    minimum = proof.get("min_per_class")
    if type(minimum) is not int or minimum < 2:
        raise ValueError("minimum par classe invalide")
    if check_threshold(proof.get("threshold")) != data["threshold"] or proof.get("head_sha256") != data["head_sha256"]:
        raise ValueError("validation incohérente avec le seuil ou la tête")
    if check_threshold(data.get("candidate_threshold")) != data["threshold"] or proof.get("unit") != "image":
        raise ValueError("seuil candidat ou unité de validation incohérente")
    if check_threshold(proof.get("min_sensitivity")) == 0 or check_threshold(proof.get("max_false_alert_rate")) == 1:
        raise ValueError("objectifs de validation invalides")
    for group in (data, proof):
        n = group.get("patients")
        cases = group.get("patients_with_dr")
        if type(n) is not int or type(cases) is not int or min(cases, n - cases) < minimum:
            raise ValueError("effectifs par classe insuffisants")
        images = group.get("images")
        if type(images) is not int or images < n or (group is data and images < MIN_THRESHOLD_IMAGES):
            raise ValueError("effectif d’images incohérent")
    if check_threshold(proof.get("sensitivity")) < check_threshold(proof.get("min_sensitivity")):
        raise ValueError("sensibilité de validation insuffisante")
    if check_threshold(proof.get("false_alert_rate")) > check_threshold(proof.get("max_false_alert_rate")):
        raise ValueError("trop de fausses alertes en validation")


class SiteCalibration:
    """Recalage chargé depuis un fichier, refusé pour une autre tête que la sienne. `threshold` vaut
    None pour un fichier v1 (probabilité recalée seulement)."""

    def __init__(self, path: str | Path, head_sha256: str):
        self.path = Path(path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("schema") not in (SCHEMA_V1, SCHEMA)
            or data.get("finding") != FINDING
        ):
            raise ValueError(f"{self.path} n'est pas un recalage de site ({SCHEMA}, {FINDING})")
        if data.get("head_sha256") != head_sha256:
            raise ValueError(f"{self.path} a été appris pour une autre tête : recaler avec la tête chargée")
        try:
            a, b = check_params(data.get("a"), data.get("b"))
        except ValueError as error:
            raise ValueError(f"{self.path} : {error}") from None
        self.a, self.b, self.site = a, b, data.get("site")
        self.patients = data.get("patients")
        if type(self.patients) is not int or self.patients < MIN_PATIENTS:
            raise ValueError("effectif patient invalide")
        self.threshold = None
        if data["schema"] == SCHEMA and data.get("threshold") is not None:
            try:
                self.threshold = check_threshold(data["threshold"])
                check_validation(data)
            except ValueError as error:
                raise ValueError(f"{self.path} : {error}") from None

    def __call__(self, p: float) -> float:
        return float(1 / (1 + np.exp(-(self.a * logit(p) + self.b))))
