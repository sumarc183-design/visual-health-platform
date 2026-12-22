#!/usr/bin/env python3
"""Prédit les maladies sur une ou plusieurs images de fond d'œil nouvelles.

Même chaîne que l'entraînement (src/pipeline/inference.py) : contrôle
qualité, prétraitement enregistré dans la tête, modèle figé, tête, puis
décision par maladie avec les seuils choisis sur la validation
(results/decision_<dataset>.json, produits par scripts/decision_metrics.py).

Politiques de seuil :
- `f1` (défaut) : compromis entre maladies ratées et fausses alertes ;
- `sensitivity` : dépistage, vise à rater peu de malades (sensibilité
  ≥ 0,90 en validation) au prix de nombreuses fausses alertes.

Les seuils publiés correspondent aux têtes du run publié (crop-mask,
30 epochs, graine 42) ; avec une autre tête, recalculer les seuils.

Le modèle se choisit avec la tête, qui indique le sien : RETFound (têtes RFMiD
et ODIR) ou RETFound-Green (tête RFMiD : meilleure généralisation externe sur
la rétinopathie diabétique, moins bon sur la DMLA ; voir README). Le
checkpoint doit être celui de la tête, sinon la prédiction est refusée.

Peau (aide en dermoscopie, pas un outil de dépistage) : `--skin` charge la tête servie
depuis le 20 novembre (décision du tuteur), PanDerm-Large appris sur ISIC 2019
(`heads/isic2019_panderm_head.pt`, 8 classes), avec le seuil « sensibilité » choisi sur
la validation ISIC 2019 (`results/decision_isic2019_panderm.json`). Validation externe
sur DERM12345 (Turquie, base vue ni par PanDerm ni par ISIC) : AUROC du mélanome 0,947
[0,930 ; 0,962] ; à ce seuil, 92 % des mélanomes repérés et 20 % de fausses alertes. En
dépistage de population (ISIC 2020, 1,8 % de mélanomes), aucun seuil ne donne de
compromis acceptable. Poids PanDerm sous CC BY-NC-ND 4.0 : non commercial. L'ancienne
tête DINOv2-B (`heads/isic2019_dinov2b_head.pt`, `results/decision_isic2019_dinov2b.json`)
reste utilisable avec `--head`.
Contrôle qualité propre à la peau (flou au centre de l'image, seuil calibré sur ISIC
2019 ; `--reject-unusable` refuse les images floues). Dermoscopie uniquement (périmètre
décidé avec le tuteur le 2 décembre) : sur photos de smartphone, la tête repère mal les
cancers (PAD-UFES-20 : AUROC 0,594, docs/plans/photos_cliniques.md), et le routeur ne
distingue pas une photo de peau d'une dermoscopie (SLICE-3D : 91 % envoyées en dermoscopie).
Toute tête peau, par `--skin` ou `--head`, exige donc `--dermoscopie` (« image prise avec un
dermatoscope ») ; sans elle, la prédiction est refusée (plan docs/plans/declaration_dermoscopie.md).

Image non lue (absente, illisible, gris à plus de 8 bits) : signalée avec sa raison, sans score ;
les autres images du lot sont analysées, le JSON est écrit et le code de sortie vaut 1.

Contrôle du type d'image (actif par défaut depuis le 12 novembre, décision du tuteur) :
le routeur de modalité vérifie que l'image ressemble au type de la tête (fond d'œil ou
peau) et avertit sinon, sans jamais bloquer (`src/pipeline/modality_check.py`). Sans les
poids DINOv2-B du routeur, la prédiction se fait avec un avertissement ;
`--no-modality-check` le désactive.

Avertissement qualité (`--quality-warning`, fonds d'œil, désactivé par défaut) : détecteur
appris sur les notes d'experts de DeepDRiD (DINOv2-B + régression logistique, seuil 0,989),
validé sur DDR pour les images non gradables (AUROC 0,80, 67 % signalées, 17 % de fausses
alertes, 44 % sur les rétinopathies proliférantes). N'avertit que ; ne bloque jamais et ne
change pas le résultat (`src/pipeline/quality_warning.py`, docs/QUALITE_EXPOSITION.md).

Dépistage de la rétinopathie diabétique : `--dr-screening` charge la tête Green
apprise sur RFMiD + EyePACS (`heads/dr_screening_green_head.pt`) et son seuil choisi sur
la validation EyePACS (politique `sensitivity`). Sur Messidor-2 (France, vue par aucun
des modèles, 16 nov.) : 83 % des rétinopathies repérées [80 % ; 86 %], 94 % des cas à
adresser, mais spécificité 0,41 (plus d'une fausse alerte pour deux images saines) ;
IDRiD (Inde) : 95 %, spécificité 0,49, sur 473 images après retrait de 43 images communes
avec l'entraînement (même ville que RFMiD). Sur DDR : 87 %, spécificité 0,52, chiffres
peut-être optimistes (DDR fait partie du pré-entraînement de Green, découvert le 13 nov.).

Décision par patient (`--patient-eyes G D ...`, avec `--dr-screening`, désactivée par
défaut, accordée par le tuteur le 26 nov.) : toutes les images sont celles d'un même
patient, une lettre par image (G : œil gauche, D : œil droit). Moyenne des scores de chaque
œil, maximum des deux yeux, seuil choisi par patient sur EyePACS (règle B,
`src/pipeline/patient_decision.py`). DeepDRiD : sensibilité 0,917, spécificité 0,577 contre
0,239 ; Messidor-2 : borne basse de la sensibilité 0,779. La décision par image reste
affichée.

Zone « à revoir » (`--review-band`, avec `--skin`, désactivée par défaut, plan validé par le
tuteur le 26 nov.) : un score de mélanome proche du seuil est signalé (« Relecture
nécessaire »). Sur MILK10k, 6,4 % des lésions (336 sur 5 240) sont signalées ; hors de cette zone,
sensibilité 0,829 contre 0,802 et spécificité 0,863 contre 0,843. N'avertit que ; la décision
affichée ne change pas (`src/pipeline/review_band.py`). Non retenue pour la rétinopathie.

Outil de recherche, non validé cliniquement : les décisions ne sont pas un
diagnostic.

Exemple :
    python predict.py image1.jpg image2.png \\
        --head heads/odir_crop-mask_head.pt \\
        --checkpoint third_party/retfound/checkpoints/RETFound_mae_natureCFP.pth \\
        --thresholds results/decision_odir.json --policy f1 --out predictions.json
    python predict.py image1.jpg \\
        --head heads/rfmid_green_head.pt \\
        --checkpoint third_party/retfound_green/retfoundgreen_statedict.pth \\
        --thresholds results/decision_rfmid_green.json
    python predict.py image1.jpg --dr-screening
    python predict.py lesion.jpg --skin --dermoscopie
    python predict.py image1.jpg --glaucoma   # démonstration locale (tête non distribuée)
    python predict.py lesion.jpg --skin --dermoscopie --review-band
    python predict.py image1.jpg --dr-screening --explain cartes/
    python predict.py og1.jpg og2.jpg od1.jpg --dr-screening --patient-eyes G G D

Localisation (`--explain DOSSIER`) : pour chaque maladie positive (3 au plus), une image
PNG montre en rouge les zones dont le masquage fait baisser le score (carte d'occlusion,
mesurée sur IDRiD le 6 novembre pour la rétinopathie : avec Green, les cartes suivent les
lésions au-delà de leur position typique et évitent le disque optique, mais l'accord reste
modeste, AUROC au pixel 0,66 ; avec RETFound, pas mieux que la position ; retrouvé sur DDR,
second centre, le 4 décembre : AUROC 0,67, écart à la position +0,12, mesure non aveugle car
DDR est dans le pré-entraînement de Green ; rien de mesuré pour les autres maladies ni pour
la peau). Ce n'est pas une
segmentation des lésions. Seconde planche, une par image (RETFound-Green, fond d'œil) : où
sont probablement les lésions de rétinopathie (segmentation par case apprise sur IDRiD) ;
AUROC au pixel 0,86 sur IDRiD test et sur DDR, contre 0,66 et 0,67 pour l'occlusion
(4 décembre, docs/plans/cartes_explain.md). Elle ne dit pas ce qui fait monter le score.
Durée : voir docs/guide/prediction.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.eval.provenance import run_info  # noqa: E402
from src.explainability.lesion_cells import LESION_MODEL, LesionCells, coloured_cells, lesion_overlay  # noqa: E402
from src.explainability.occlusion import overlay  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.image_check import read_error  # noqa: E402
from src.pipeline.inference import DISCLAIMER, SCORE_NOTE, THRESHOLD_POLICIES, Prediction, Predictor  # noqa: E402
from src.pipeline.patient_decision import EYES, load_patient_rule  # noqa: E402
from src.pipeline.quality_warning import MESSAGE as QUALITY_MESSAGE  # noqa: E402
from src.pipeline.registry import DERMOSCOPY_REQUIRED, LOCAL_ONLY, REGISTRY, head_warning  # noqa: E402
from src.pipeline.review_band import MESSAGE as REVIEW_MESSAGE  # noqa: E402
from src.pipeline.review_band import load_review_band  # noqa: E402

# Format de --out (constat N3, audit du 23 nov.) : {"schema", "provenance" du run (tête, checkpoint,
# seuils et leurs empreintes, préparation, commit), "predictions" : une entrée par image}.
OUTPUT_SCHEMA = "visual-health/predictions-v3"

# Préréglages des options --dr-screening et --skin : registre des têtes servies
# (src/pipeline/registry.py, origine et décision de chaque tête).
DR_SCREENING = REGISTRY["dr_screening"].preset()
SKIN = REGISTRY["skin"].preset()
GLAUCOMA = REGISTRY["glaucoma"].preset()
POLICY_NOTES = {
    "sensitivity": (
        "Seuils « sensibilité » : réglés bas pour ne pas manquer de cas. Positif = à examiner, "
        "pas un diagnostic ; plusieurs classes peuvent être positives pour une même image."
    ),
}


def finding_line(name: str, finding: dict, missing: str) -> str:
    """Ligne affichée pour une classe : score, seuil appliqué (s'il existe) et décision."""
    threshold = finding.get("threshold")
    seuil = "" if threshold is None else f"  (seuil {threshold:.3g})"
    return f"  {name:>6s} : {finding['probability']:.3f}{seuil}  {finding['decision'] or missing}"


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
MAPS_HIDDEN = "Cartes non affichées : le type d'image ne correspond pas à l'usage choisi."


def explain(
    predictor: Predictor,
    prediction: Prediction,
    image: Path,
    out_dir: Path,
    limit: int,
    lesions: LesionCells | None = None,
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
        result = predictor.explain(image, name)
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
        "why": "où sont probablement les lésions (pas ce qui fait monter le score)",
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


def print_patient(patient: dict) -> None:
    print("\nDécision par patient (deux yeux)")
    for warning in patient["warnings"]:
        print(f"  ⚠ {warning}")
    for eye, e in patient["eyes"].items():
        odd = ", image signalée" if e.get("flagged") else ""
        print(f"  {EYES[eye]} : score moyen {e['score']:.3f} ({e['images']} image(s){odd})")
    if patient["refer"] is not None:
        verdict = "à adresser" if patient["refer"] else "pas d'adressage"
        print(f"  Rétinopathie, patient : {patient['score']:.3f} (seuil {patient['threshold']:.3f}) → {verdict}")


def safe_console() -> None:
    """Console Windows classique (cp1252) : un caractère non affichable (« ⚠ », « œ » selon la
    page de code) est remplacé au lieu de faire planter l'affichage, après le calcul."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def main() -> None:
    safe_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", type=Path, nargs="+", help="Images (fond d'œil, ou peau avec une tête peau)")
    parser.add_argument("--head", type=Path, default=None, help="Tête sauvegardée par run_baseline.py --save-head")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint du modèle (celui de la tête)")
    parser.add_argument("--thresholds", type=Path, default=None, help="results/decision_<dataset>.json")
    parser.add_argument("--policy", choices=THRESHOLD_POLICIES, default=None, help="f1 par défaut")
    parser.add_argument(
        "--dr-screening",
        action="store_true",
        help="Réglage dépistage de la rétinopathie diabétique (tête Green RFMiD + EyePACS, seuil sensibilité)",
    )
    parser.add_argument(
        "--skin",
        action="store_true",
        help="Tête peau servie (PanDerm, ISIC 2019, seuil sensibilité) : aide en dermoscopie",
    )
    parser.add_argument(
        "--glaucoma",
        action="store_true",
        help="Glaucome (RETFound, AIROGS, seuil sensibilité) : démonstration locale, tête non distribuée",
    )
    parser.add_argument(
        "--dermoscopie",
        action="store_true",
        help="Tête peau (--skin ou --head), obligatoire : déclare que l'image a été prise avec un dermatoscope",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trust-checkpoint", action="store_true", help="Voir run_baseline.py --trust-checkpoint")
    parser.add_argument(
        "--reject-unusable", action="store_true", help="Pas de prédiction si le contrôle qualité échoue"
    )
    parser.add_argument(
        "--allow-unverified-thresholds",
        action="store_true",
        help="Accepte un fichier de seuils sans identité de tête (historique) : compatibilité non vérifiée",
    )
    parser.add_argument(
        "--no-modality-check",
        dest="modality_check",
        action="store_false",
        help="Désactive l'avertissement du routeur (actif par défaut)",
    )
    parser.add_argument("--router-head", type=Path, default=Path("heads/modality_router_v2.pt"))
    parser.add_argument("--router-checkpoint", type=Path, default=Path("third_party/dinov2/dinov2_vitb14_timm.pth"))
    parser.add_argument(
        "--quality-warning",
        action="store_true",
        help="Fonds d'œil : avertit si la visibilité semble réduite (détecteur DeepDRiD validé sur DDR)",
    )
    parser.add_argument("--quality-checkpoint", type=Path, default=Path("third_party/dinov2/dinov2_vitb14_timm.pth"))
    parser.add_argument(
        "--patient-eyes",
        nargs="+",
        choices=sorted(EYES),
        default=None,
        metavar="G|D",
        help="Avec --dr-screening : images d'un même patient, un œil par image ; ajoute la décision par patient",
    )
    parser.add_argument(
        "--review-band",
        action="store_true",
        help="Avec --skin : signale un score de mélanome proche du seuil, à revoir (ne change pas la décision)",
    )
    parser.add_argument("--out", type=Path, default=None, help="Résultats JSON")
    parser.add_argument(
        "--site-calibration",
        type=Path,
        default=None,
        help="Recalage du site (scripts/recaler_site.py) : probabilité recalée affichée, décisions inchangées",
    )
    parser.add_argument(
        "--explain",
        type=Path,
        default=None,
        metavar="DOSSIER",
        help="Enregistre la carte d'occlusion (zones qui font monter le score) des maladies positives",
    )
    parser.add_argument("--explain-max", type=int, default=3, help="Nombre maximal de cartes par image (3)")
    args = parser.parse_args()
    if args.explain_max < 1:
        parser.error("--explain-max doit valoir au moins 1")
    if sum((args.dr_screening, args.skin, args.glaucoma)) > 1:
        parser.error("--dr-screening, --skin et --glaucoma s'excluent")
    if args.glaucoma and not all(Path(p).exists() for p in (GLAUCOMA["head"], GLAUCOMA["thresholds"])):
        parser.error(LOCAL_ONLY)
    if args.dermoscopie and not args.skin and (args.head is None or args.dr_screening or args.glaucoma):
        parser.error("--dermoscopie : avec une tête peau seulement (--skin ou --head)")
    if args.skin and not args.dermoscopie:
        parser.error(DERMOSCOPY_REQUIRED)
    for flag, preset in (("dr_screening", DR_SCREENING), ("skin", SKIN), ("glaucoma", GLAUCOMA)):
        if not getattr(args, flag):
            continue
        if args.policy == "f1":
            parser.error(f"--{flag.replace('_', '-')} utilise la politique sensitivity (seule retenue pour cette tête)")
        for name, value in preset.items():
            if getattr(args, name) is None:
                setattr(args, name, value)
    args.policy = args.policy or "f1"
    if args.patient_eyes is not None:
        if not args.dr_screening:
            parser.error("--patient-eyes : avec --dr-screening seulement (règle mesurée sur cette tête)")
        if len(args.patient_eyes) != len(args.images):
            parser.error("--patient-eyes : une lettre (G ou D) par image, dans le même ordre")
    if args.review_band and not args.skin:
        parser.error("--review-band : avec --skin seulement (zone mesurée pour le mélanome de cette tête)")
    if args.head is None or args.checkpoint is None:
        parser.error("--head et --checkpoint sont requis (ou --dr-screening, --skin, --glaucoma)")

    predictor = Predictor(
        args.head,
        args.checkpoint,
        args.thresholds,
        policy=args.policy,
        device=args.device,
        trust_checkpoint=True if args.trust_checkpoint else None,
        allow_unverified_thresholds=args.allow_unverified_thresholds,
    )
    # La déclaration et l'avertissement suivent la tête chargée, pas l'option qui l'a choisie.
    if predictor.modality == "dermoscopy" and not args.dermoscopie:
        parser.error(DERMOSCOPY_REQUIRED)
    if predictor.modality != "dermoscopy" and args.dermoscopie:
        parser.error("--dermoscopie : la tête chargée n'est pas une tête peau")
    caution = head_warning(args.head, predictor.modality)
    site = None
    if args.site_calibration is not None:
        from src.pipeline.site_calibration import FINDING, SiteCalibration

        if FINDING not in predictor.class_names:
            parser.error("--site-calibration : recalage du dépistage de la rétinopathie seulement")
        try:
            site = SiteCalibration(args.site_calibration, predictor.provenance["head_sha256"])
        except ValueError as error:
            parser.error(f"--site-calibration : {error}")
    lesions = None
    if args.explain is not None and LESION_MODEL.exists():
        lesions = LesionCells(LESION_MODEL)
        if (reason := lesions.incompatibility(predictor.provenance)) is not None:
            print(f"Seconde planche de --explain non produite : {reason}.")
            lesions = None
    check, extra = None, []
    provenance = {
        **predictor.provenance,
        "router_head": None,
        "router_head_sha256": None,
        "router_checkpoint_sha256": None,
        "router_checkpoint_check": "non demandé",
        "quality_warning": None,
        "site_calibration": None if site is None else str(site.path),
        "site_calibration_sha256": None if site is None else file_fingerprint(site.path),
        "site": None if site is None else site.site,
        "reject_unusable": args.reject_unusable,
        "declared_image_type": "dermoscopie" if args.dermoscopie else None,
        "lesion_model": None if lesions is None else str(lesions.path),
        "lesion_model_sha256": None if lesions is None else file_fingerprint(lesions.path),
        "run": run_info(),
    }
    if args.modality_check:
        from src.pipeline.modality_check import ModalityCheck

        if args.router_checkpoint.exists() and args.router_head.exists():
            check = ModalityCheck(args.router_head, args.router_checkpoint)
            provenance["router_head"] = str(args.router_head)
            provenance["router_head_sha256"] = file_fingerprint(args.router_head)
            provenance["router_checkpoint_sha256"] = check.checkpoint_sha256
            provenance["router_checkpoint_check"] = check.checkpoint_check
        else:
            provenance["router_checkpoint_check"] = "impossible : poids du routeur absents"
            extra.append(f"Type d'image non vérifié : poids du routeur absents ({args.router_checkpoint}).")
    quality = None
    if args.quality_warning:
        if predictor.modality != "fundus":
            parser.error("--quality-warning : fonds d'œil seulement (détecteur appris sur DeepDRiD)")
        from src.pipeline.quality_warning import QualityWarning

        same = check is not None and args.router_checkpoint.resolve() == args.quality_checkpoint.resolve()
        quality = QualityWarning(args.quality_checkpoint, backbone=check.backbone if same else None)
        provenance["quality_warning"] = quality.provenance
    patient_rule = None
    if args.patient_eyes is not None:
        patient_rule = load_patient_rule(args.head, args.thresholds)
        provenance["patient_decision"] = patient_rule.provenance
    review = None
    if args.review_band:
        review = load_review_band(args.head, args.thresholds)
        provenance["review_band"] = review.provenance
    results = []
    for image in args.images:
        if (error := read_error(image)) is not None:
            quality_report = {"usable": False, "blur_score": None, "reasons": [error]}
            unread = Prediction(image=str(image), quality=quality_report, findings={}, rejected=True, error=error)
            print(f"\n{image} : non lue ({error}), aucun score")
            results.append(unread.to_dict())
            continue
        prediction = predictor.predict(image, reject_unusable=args.reject_unusable)
        prediction.image_sha256 = file_fingerprint(image)
        prediction.warnings.extend(extra)
        if caution is not None:
            prediction.warnings.append(caution)
        if check is not None:
            seen = check(image, declared=predictor.modality)
            prediction.modality = seen.to_dict()
            if seen.warning:
                prediction.warnings.append(seen.warning)
        if quality is not None and not prediction.rejected:
            opinion = quality(image)
            prediction.quality["learned_warning"] = opinion.to_dict()
            if opinion.flagged:
                prediction.warnings.append(QUALITY_MESSAGE)
        if prediction.rejected:  # contrôle qualité échoué : pas passée dans le modèle
            print(f"\n{image} : refusée par le contrôle qualité ({' ; '.join(prediction.quality['reasons'])})")
            results.append(prediction.to_dict())
            continue
        band = None
        if review is not None:
            melanoma = prediction.findings[review.provenance["class"]]
            if melanoma.get("threshold") != review.threshold:
                raise ValueError("zone « à revoir » : seuil appliqué différent de celui de la zone")
            band = review.check(melanoma["probability"])
            if band["to_review"]:
                prediction.warnings.append(REVIEW_MESSAGE)
        if args.explain is not None and prediction.modality is not None and not prediction.modality["agrees"]:
            prediction.warnings.append(MAPS_HIDDEN)
        elif args.explain is not None:
            prediction.explanations = explain(predictor, prediction, image, args.explain, args.explain_max, lesions)
            if (message := no_colour_warning(prediction.explanations)) is not None:
                prediction.warnings.append(message)
        if site is not None:
            dr = prediction.findings["DR"]
            dr["site_probability"] = site(dr["probability"])
        results.append(prediction.to_dict(review_band=band))
        print(f"\n{image} : {results[-1]['status']}")
        for warning in prediction.warnings:
            print(f"  ⚠ {warning}")
        for item in prediction.explanations or []:
            share = item["outside_retina_share"]
            outside = "" if share is None else f", {share:.0%} de l'effet hors de la rétine"
            print(f"  Carte {item['class']} ({item['why']}{outside}) : {item['file']}")
        if args.thresholds is not None and args.policy in POLICY_NOTES:
            print(f"  {POLICY_NOTES[args.policy]}")
        missing = "score seul (pas de seuil)" if args.thresholds is None else "pas de décision (preuve insuffisante)"
        print(f"  {SCORE_NOTE}")
        for name, finding in sorted(prediction.findings.items(), key=lambda kv: -kv[1]["probability"]):
            print(finding_line(name, finding, missing))
        if site is not None:
            recaled = results[-1]["findings"]["DR"]["site_probability"]
            print(f"  Probabilité recalée sur le site ({site.site}) : {recaled:.3f} ; décision inchangée")
    patient = None
    if patient_rule is not None:
        scores = [None if r["rejected"] else r["findings"]["DR"]["probability"] for r in results]
        flagged = [r.get("modality") is not None and not r["modality"].get("agrees", True) for r in results]
        patient = patient_rule.decide(args.patient_eyes, scores, flagged)
        print_patient(patient)
    print(f"\n{DISCLAIMER}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        export = {"schema": OUTPUT_SCHEMA, "provenance": provenance, "predictions": results}
        if patient is not None:
            export["patient_decision"] = patient
        args.out.write_text(json.dumps(export, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"Résultats : {args.out}")
    if unreadable := sum("error" in r for r in results):
        raise SystemExit(f"{unreadable} image(s) non lue(s) sur {len(results)}")  # code de sortie 1


if __name__ == "__main__":
    main()
