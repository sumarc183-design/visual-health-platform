"""Ce que `predict.py` et la démo partagent pour servir une image : la prédiction avec ses
contrôles, les cartes de `--explain` et le recalage sur un site.

Un seul code pour les deux, pour que la démo ne s'écarte pas de `predict.py` : avec deux copies,
une règle (cartes masquées quand le routeur contredit l'usage) avait d'abord manqué à l'une d'elles.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from PIL import Image

from src.explainability.lesion_cells import LesionCells, coloured_cells, lesion_overlay
from src.explainability.occlusion import overlay
from src.models.embedding_cache import file_fingerprint
from src.pipeline.inference import Prediction, Predictor

POLICY_NOTES = {
    "sensitivity": (
        "Seuils « sensibilité » : réglés bas pour ne pas manquer de cas. Positif = à examiner, "
        "pas un diagnostic ; plusieurs classes peuvent être positives pour une même image."
    ),
}


def map_name(image: Path, name: str) -> str:
    """Nom de carte propre à chaque image (constat F2 de l'audit du 20 nov. 2026).

    Le nom lisible est suivi de l'extension et d'une empreinte du chemin absolu : deux
    images de même nom (dossiers ou extensions différents) ne s'écrasent plus. Relancer
    sur la même image remplace ses propres cartes.
    """
    tag = hashlib.sha256(str(image.resolve()).encode("utf-8")).hexdigest()[:8]
    ext = image.suffix.lstrip(".").lower() or "noext"
    return f"{image.stem}_{ext}_{tag}_{name}.png"


# Décidé le 11 décembre 2026 : sur FDR26, rien n'est coloré sur 31 % des rétinopathies modérées ou plus.
NO_COLOUR_MESSAGE = "Carte des lésions : aucune zone colorée. Cela ne veut pas dire que l'œil est sain."

# Le routeur avertit sans bloquer (décision du 12 nov.) ; une carte, elle, tromperait. Règle de la démo aussi.
MAPS_HIDDEN = "Cartes non affichées. Vérifier la qualité et le type de l’image."


def explain(
    predictor: Predictor,
    prediction: Prediction,
    image: Path,
    out_dir: Path,
    limit: int,
    lesions: LesionCells | None = None,
    should_stop=None,
) -> list[dict]:
    """Cartes d'occlusion des maladies positives (les plus probables d'abord, `limit` au plus) ;
    sans maladie positive, celle de la maladie la plus probable, signalée comme telle. Avec
    `lesions` (RETFound-Green, fond d'œil), une seconde planche : où sont probablement les
    lésions de rétinopathie (segmentation par case), une par image."""
    ranked = sorted(prediction.findings.items(), key=lambda kv: -kv[1]["probability"])
    chosen = [(name, "positif") for name, f in ranked if f["decision"] == "positif"][:limit]
    if not chosen:
        chosen = [(ranked[0][0], "aucune maladie positive : la plus probable")]
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for name, why in chosen:
        stop = {} if should_stop is None else {"should_stop": should_stop}  # arrêt demandé dans la démo
        result = predictor.explain(image, name, **stop)
        path = out_dir / map_name(image, name)
        Image.fromarray(overlay(result["image"], result["heat"])).save(path)
        share = result.get("outside_retina_share")
        items.append(
            {
                "kind": "occlusion",
                "class": name,
                "why": why,
                "file": str(path),
                "logit": result["logit"],
                "patch": result["patch"],
                "stride": result["stride"],
                "outside_retina_share": None if share is None or math.isnan(share) else share,
            }
        )
    if lesions is not None:
        items.append(lesion_map(predictor, prediction, image, out_dir, lesions))
    return items


def lesion_map(predictor: Predictor, prediction: Prediction, image: Path, out_dir: Path, lesions: LesionCells) -> dict:
    """Seconde planche : où sont probablement les lésions de rétinopathie."""
    tokens, prepared = predictor.patch_tokens(image)
    probabilities = lesions.probabilities(tokens)
    show = any(f["decision"] == "positif" for f in prediction.findings.values())
    path = out_dir / map_name(image, "lesions")
    Image.fromarray(lesion_overlay(prepared, probabilities, lesions.floor, show)).save(path)
    return {
        "kind": "segmentation",
        "class": "lésions de rétinopathie",
        "why": "Localisation par RETFound-Green, indépendante du calcul de K1",
        "file": str(path),
        "model": str(lesions.path),
        "max_probability": float(probabilities.max()),
        "floor": lesions.floor,
        "coloured_cells": None
        if lesions.floor is None
        else int(coloured_cells(prepared, probabilities, lesions.floor, show).sum()),
        "shown": show if lesions.floor is not None else None,
        "outside_retina_share": None,
    }


def no_colour_warning(explanations: list[dict]) -> str | None:
    """Message si la carte des lésions ne colore aucune case (None sans plancher, comme la v1)."""
    if any(item.get("coloured_cells") == 0 for item in explanations):
        return NO_COLOUR_MESSAGE
    return None


def analyse(
    predictor, image: Path, warnings=(), check=None, reject_unusable: bool = False, require_router: bool = False
) -> Prediction:
    """Prédiction d'une image, avec son empreinte, les avertissements donnés (dans cet ordre, les
    vides omis) puis l'avis du routeur du type d'image (`check` ; None : pas de contrôle)."""
    prediction = predictor.predict(image, reject_unusable=True) if reject_unusable else predictor.predict(image)
    prediction.image_sha256 = file_fingerprint(image)
    prediction.warnings.extend(warning for warning in warnings if warning)
    if check is not None:
        seen = check(image, declared=predictor.modality)
        prediction.modality = seen.to_dict()
        if seen.warning:
            prediction.warnings.append(seen.warning)
    if check is None and require_router:
        prediction.modality = {"agrees": False, "available": False}
    if maps_hidden(prediction):
        for finding in prediction.findings.values():
            finding["decision"] = None
        prediction.warnings.append("Contrôle non satisfait. Scores techniques seuls, décision suspendue.")
    return prediction


def maps_hidden(prediction: Prediction) -> bool:
    """Masquer les cartes en cas de type incompatible ou de qualité insuffisante."""
    return prediction.quality.get("usable") is False or (
        prediction.modality is not None and prediction.modality.get("agrees") is not True
    )


def recalibrate(prediction: Prediction, site) -> None:
    """Probabilité recalée sur le site (`site_probability`) et, si le fichier du site a un seuil, décision
    à ce seuil (`threshold_source` « site », seuil servi gardé dans `served_threshold`). Sans décision
    servie (preuve insuffisante), aucune n'est créée. Rien si le routeur contredit l'usage : ces images
    sont exclues de l'apprentissage du recalage (scripts/recaler_site.py) et gardent le seuil servi."""
    if site is not None and "DR" in prediction.findings and not maps_hidden(prediction):
        finding = prediction.findings["DR"]
        finding["site_probability"] = site(finding["probability"])
        if site.threshold is not None and finding["decision"] is not None:
            finding["served_threshold"] = finding["threshold"]
            finding["threshold"] = site.threshold
            finding["threshold_source"] = "site"
            finding["decision"] = "positif" if finding["probability"] >= site.threshold else "négatif"
