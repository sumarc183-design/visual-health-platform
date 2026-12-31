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
depuis le 20 novembre, PanDerm-Large appris sur ISIC 2019
(`heads/isic2019_panderm_head.pt`, 8 classes), avec le seuil « sensibilité » choisi sur
la validation ISIC 2019 (`results/decision_isic2019_panderm.json`). Validation externe
sur DERM12345 (Turquie, base vue ni par PanDerm ni par ISIC) : AUROC du mélanome 0,947
[0,930 ; 0,962] ; à ce seuil, 92 % des mélanomes repérés et 20 % de fausses alertes. En
dépistage de population (ISIC 2020, 1,8 % de mélanomes), aucun seuil ne donne de
compromis acceptable. Poids PanDerm sous CC BY-NC-ND 4.0 ; usage commercial accordé. L'ancienne
tête DINOv2-B (`heads/isic2019_dinov2b_head.pt`, `results/decision_isic2019_dinov2b.json`)
reste utilisable avec `--head`.
Contrôle qualité propre à la peau (flou au centre de l'image, seuil calibré sur ISIC
2019 ; `--reject-unusable` refuse les images floues). Dermoscopie uniquement (périmètre
décidé le 2 décembre) : sur photos de smartphone, la tête repère mal les
cancers (PAD-UFES-20 : AUROC 0,594, docs/plans/photos_cliniques.md), et le routeur ne
distingue pas une photo de peau d'une dermoscopie (SLICE-3D : 91 % envoyées en dermoscopie).
Toute tête peau, par `--skin` ou `--head`, exige donc `--dermoscopie` (« image prise avec un
dermatoscope ») ; sans elle, la prédiction est refusée (plan docs/plans/declaration_dermoscopie.md).

Image non lue (absente, illisible, gris à plus de 8 bits) : signalée avec sa raison, sans score ;
les autres images du lot sont analysées, le JSON est écrit et le code de sortie vaut 1.

Contrôle du type d'image (actif par défaut depuis le 12 novembre) :
le routeur de modalité vérifie que l'image ressemble au type de la tête (fond d'œil ou
peau). En cas de désaccord ou de poids absents, seuls les scores techniques restent.
`--no-modality-check` est un mode de recherche sans décision patient ni repère de stade ≥ 2.

Avertissement qualité (`--quality-warning`, fonds d'œil, désactivé par défaut) : détecteur
appris sur les notes d'experts de DeepDRiD (DINOv2-B + régression logistique, seuil 0,989),
validé sur DDR pour les images non gradables (AUROC 0,80, 67 % signalées, 17 % de fausses
alertes, 44 % sur les rétinopathies proliférantes). N'avertit que ; ne bloque jamais et ne
change pas le résultat (`src/pipeline/quality_warning.py`, docs/QUALITE_EXPOSITION.md).

Dépistage de la rétinopathie diabétique : `--dr-screening` charge le réseau classique K1
(ConvNeXt-Tiny réentraîné sur RFMiD + EyePACS ; corps `third_party/k1/k1_convnext_tiny.pt`, hors
dépôt, dernière couche `heads/dr_screening_k1_head.pt`) et son seuil choisi sur la validation
EyePACS (politique `sensitivity`, 0,0452). Au seuil fixé : sensibilité 0,962 et spécificité 0,632 sur
MMRDR (11 118 images), 0,906 et 0,634 sur Jichi (1 370 patients), 0,993 et 0,827 sur SUSTech-SYSU ;
au Paraguay 0,977 et 0,561. C'est le seuil recommandé : il manque le moins de cas ; la charge de
relecture se vérifie sur chaque site (docs/plans/k1_depistage.md, k1_paraguay_seuil_local.md).
Le dépistage précédent (Green figé, `heads/dr_screening_green_head.pt`) reste disponible par `--head`.
Avec K1, la carte des zones (`--explain`) est faite par RETFound-Green, chargé à part sur la même image.

Décision par patient (`--patient-eyes G D ...`, avec `--dr-screening`, désactivée par
défaut, ajoutée le 26 nov.) : toutes les images sont celles d'un même
patient, une lettre par image (G : œil gauche, D : œil droit). Moyenne des scores de chaque
œil, maximum des deux yeux, seuil choisi par patient sur EyePACS (règle B,
`src/pipeline/patient_decision.py`). Deux yeux vérifiés sont requis. La décision
par image reste affichée.

Zone « à revoir » (`--review-band`, avec `--skin`, désactivée par défaut, plan validé le
26 nov.) : un score de mélanome proche du seuil est signalé (« Relecture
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
import importlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parent))

if TYPE_CHECKING:  # pour la lecture du code ; à l'exécution, `_load()` importe ces noms
    import torch

    from src.eval.provenance import run_info
    from src.explainability.lesion_cells import LESION_MODEL, LesionCells
    from src.models.embedding_cache import file_fingerprint
    from src.pipeline.image_check import read_error
    from src.pipeline.inference import DISCLAIMER, SCORE_NOTE, THRESHOLD_POLICIES, Prediction, Predictor
    from src.pipeline.patient_decision import EYES, PatientRuleUnavailable, load_patient_rule
    from src.pipeline.quality_warning import MESSAGE as QUALITY_MESSAGE
    from src.pipeline.referable import apply_referable, find_referable
    from src.pipeline.registry import DERMOSCOPY_REQUIRED, GREEN_CHECKPOINT, LOCAL_ONLY, REGISTRY, head_warning
    from src.pipeline.review_band import MESSAGE as REVIEW_MESSAGE
    from src.pipeline.review_band import load_review_band
    from src.pipeline.serving import (  # noqa: F401 (noms gardés : importés par les tests et la doc)
        MAPS_HIDDEN,
        NO_COLOUR_MESSAGE,
        POLICY_NOTES,
        analyse,
        explain,
        lesion_map,
        map_name,
        maps_hidden,
        no_colour_warning,
        recalibrate,
    )

    DR_SCREENING: dict = {}
    SKIN: dict = {}
    GLAUCOMA: dict = {}

# Format de --out (constat N3, audit du 23 nov.) : {"schema", "provenance" du run (tête, checkpoint,
# seuils et leurs empreintes, préparation, commit), "predictions" : une entrée par image}.
OUTPUT_SCHEMA = "visual-health/predictions-v3"

# Choix des options, connus sans charger torch ; vérifiés contre leur source par `_load()`.
POLICY_CHOICES = ("f1", "sensitivity")
EYE_CHOICES = ("D", "G")

_HEAVY = {
    # nom : (module, attribut) ; attribut None = le module lui-même
    "torch": ("torch", None),
    "run_info": ("src.eval.provenance", "run_info"),
    "LESION_MODEL": ("src.explainability.lesion_cells", "LESION_MODEL"),
    "LesionCells": ("src.explainability.lesion_cells", "LesionCells"),
    "file_fingerprint": ("src.models.embedding_cache", "file_fingerprint"),
    "read_error": ("src.pipeline.image_check", "read_error"),
    "DISCLAIMER": ("src.pipeline.inference", "DISCLAIMER"),
    "SCORE_NOTE": ("src.pipeline.inference", "SCORE_NOTE"),
    "THRESHOLD_POLICIES": ("src.pipeline.inference", "THRESHOLD_POLICIES"),
    "Prediction": ("src.pipeline.inference", "Prediction"),
    "Predictor": ("src.pipeline.inference", "Predictor"),
    "EYES": ("src.pipeline.patient_decision", "EYES"),
    "load_patient_rule": ("src.pipeline.patient_decision", "load_patient_rule"),
    "PatientRuleUnavailable": ("src.pipeline.patient_decision", "PatientRuleUnavailable"),
    "QUALITY_MESSAGE": ("src.pipeline.quality_warning", "MESSAGE"),
    "apply_referable": ("src.pipeline.referable", "apply_referable"),
    "find_referable": ("src.pipeline.referable", "find_referable"),
    "DERMOSCOPY_REQUIRED": ("src.pipeline.registry", "DERMOSCOPY_REQUIRED"),
    "LOCAL_ONLY": ("src.pipeline.registry", "LOCAL_ONLY"),
    "GREEN_CHECKPOINT": ("src.pipeline.registry", "GREEN_CHECKPOINT"),
    "REGISTRY": ("src.pipeline.registry", "REGISTRY"),
    "head_warning": ("src.pipeline.registry", "head_warning"),
    "REVIEW_MESSAGE": ("src.pipeline.review_band", "MESSAGE"),
    "load_review_band": ("src.pipeline.review_band", "load_review_band"),
    **{
        name: ("src.pipeline.serving", name)
        for name in (
            "MAPS_HIDDEN",
            "NO_COLOUR_MESSAGE",
            "POLICY_NOTES",
            "analyse",
            "explain",
            "lesion_map",
            "map_name",
            "maps_hidden",
            "no_colour_warning",
            "recalibrate",
        )
    },
}
# Préréglages des options --dr-screening et --skin : registre des têtes servies
# (src/pipeline/registry.py, origine et décision de chaque tête).
_PRESETS = {"DR_SCREENING": "dr_screening", "SKIN": "skin", "GLAUCOMA": "glaucoma"}
_loaded = False


def _load() -> None:
    """Imports lourds (torch, timm, modèles), une seule fois, après la lecture des options : `--help` et
    une option fausse répondent sans attendre (audit du 24 déc., P2-4). Sorties inchangées."""
    global _loaded  # noqa: PLW0603
    if _loaded:
        return
    for name, (module, attribute) in _HEAVY.items():
        imported = importlib.import_module(module)
        globals()[name] = imported if attribute is None else getattr(imported, attribute)
    for name, key in _PRESETS.items():
        globals()[name] = REGISTRY[key].preset()
    if tuple(THRESHOLD_POLICIES) != POLICY_CHOICES or tuple(sorted(EYES)) != EYE_CHOICES:
        raise RuntimeError("choix des options de predict.py différents de leur source")
    _loaded = True


def __getattr__(name: str):
    """Noms lourds demandés par les tests, la démo et la doc : chargés à la première demande."""
    if name in _HEAVY or name in _PRESETS:
        _load()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def finding_line(name: str, finding: dict, missing: str) -> str:
    """Ligne affichée pour une classe : score, seuil appliqué (s'il existe) et décision."""
    threshold = finding.get("threshold")
    seuil = "" if threshold is None else f"  (seuil {threshold:.3g})"
    return f"  {name:>6s} : {finding['probability']:.3f}{seuil}  {finding['decision'] or missing}"


def site_decision_note(result: dict) -> str:
    """Rappel affiché après la probabilité recalée : seuil du site appliqué, ou décision inchangée."""
    dr = result["findings"]["DR"]
    if dr.get("threshold_source") == "site":
        return f"décision au seuil du site {dr['threshold']:.3g} (seuil servi {dr['served_threshold']:.3g})"
    return "décision inchangée"


def print_patient(patient: dict) -> None:
    print("\nDépistage par patient — toute rétinopathie (grade ≥ 1)")
    for warning in patient["warnings"]:
        print(f"  ⚠ {warning}")
    for eye, e in patient["eyes"].items():
        odd = ", image signalée" if e.get("flagged") else ""
        print(f"  {EYES[eye]} : score moyen {e['score']:.3f} ({e['images']} image(s){odd})")
    if patient["refer"] is not None:
        verdict = patient["decision"]
        print(f"  Rétinopathie, patient : {patient['score']:.3f} (seuil {patient['threshold']:.3f}) → {verdict}")


def safe_console() -> None:
    """Console Windows classique (cp1252) : un caractère non affichable (« ⚠ », « œ » selon la
    page de code) est remplacé au lieu de faire planter l'affichage, après le calcul."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", type=Path, nargs="+", help="Images (fond d'œil, ou peau avec une tête peau)")
    parser.add_argument("--head", type=Path, default=None, help="Tête sauvegardée par run_baseline.py --save-head")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint du modèle (celui de la tête)")
    parser.add_argument("--thresholds", type=Path, default=None, help="results/decision_<dataset>.json")
    parser.add_argument("--policy", choices=POLICY_CHOICES, default=None, help="f1 par défaut")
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
    parser.add_argument("--device", default=None, help="cuda si disponible, sinon cpu")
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
        choices=EYE_CHOICES,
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
        help=(
            "Recalage du site (scripts/recaler_site.py) : probabilité recalée et, s'il en a un, seuil du site. "
            "Seuil recommandé : celui fixé d'avance, qui manque le moins de cas"
        ),
    )
    parser.add_argument(
        "--explain",
        type=Path,
        default=None,
        metavar="DOSSIER",
        help="Enregistre la carte d'occlusion (zones qui font monter le score) des maladies positives",
    )
    parser.add_argument("--explain-max", type=int, default=3, help="Nombre maximal de cartes par image (3)")
    return parser


def check_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Contrôle les options et applique le préréglage choisi (après `_load()`)."""
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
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


def run_provenance(args, predictor, site, lesions) -> dict:
    """Provenance du lot ; le routeur et l'avertissement qualité la complètent ensuite."""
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
        "site_threshold": None if site is None else site.threshold,
        "reject_unusable": args.reject_unusable,
        "declared_image_type": "dermoscopie" if args.dermoscopie else None,
        "lesion_model": None if lesions is None else str(lesions.path),
        "lesion_model_sha256": None if lesions is None else file_fingerprint(lesions.path),
        "lesion_tokens_sha256": None if lesions is None else predictor.tokens_provenance()["checkpoint_sha256"],
        "run": run_info(),
    }
    return provenance


def modality_router(args, provenance: dict, extra: list):
    """Routeur de modalité s'il est demandé et ses poids présents, sinon un avertissement."""
    check = None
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
    if not args.modality_check:
        extra.append("Contrôle de modalité désactivé. Usage technique seulement.")
    return check


def process_image(image, args, predictor, warnings, check, quality, review, lesions, site, referable=None) -> dict:
    """Analyse une image et affiche son résultat ; renvoie l'entrée du JSON."""
    if (error := read_error(image)) is not None:
        quality_report = {"usable": False, "blur_score": None, "reasons": [error]}
        unread = Prediction(image=str(image), quality=quality_report, findings={}, rejected=True, error=error)
        print(f"\n{image} : non lue ({error}), aucun score")
        return unread.to_dict()
    prediction = analyse(predictor, image, warnings, check, args.reject_unusable, require_router=args.modality_check)
    if quality is not None and not prediction.rejected:
        opinion = quality(image)
        prediction.quality["learned_warning"] = opinion.to_dict()
        if opinion.flagged:
            prediction.warnings.append(QUALITY_MESSAGE)
    if prediction.rejected:  # contrôle qualité échoué : pas passée dans le modèle
        print(f"\n{image} : refusée par le contrôle qualité ({' ; '.join(prediction.quality['reasons'])})")
        return prediction.to_dict()
    recalibrate(prediction, site)  # avant les cartes : elles suivent la décision au seuil du site
    apply_referable(
        prediction, referable if check is not None else None
    )  # après le seuil du site : « à adresser » suit sa décision
    band = None
    if review is not None and not maps_hidden(prediction):
        melanoma = prediction.findings[review.provenance["class"]]
        if melanoma.get("threshold") != review.threshold:
            raise ValueError("zone « à revoir » : seuil appliqué différent de celui de la zone")
        band = review.check(melanoma["probability"])
        if band["to_review"]:
            prediction.warnings.append(REVIEW_MESSAGE)
    if args.explain is not None and maps_hidden(prediction):
        prediction.warnings.append(MAPS_HIDDEN)
    elif args.explain is not None:
        prediction.explanations = explain(predictor, prediction, image, args.explain, args.explain_max, lesions)
        if (message := no_colour_warning(prediction.explanations)) is not None:
            prediction.warnings.append(message)
    result = prediction.to_dict(review_band=band)
    print(f"\n{image} : {result['status']}")
    for warning in prediction.warnings:
        print(f"  ⚠ {warning}")
    for item in prediction.explanations or []:
        share = item["outside_retina_share"]
        outside = "" if share is None else f", {share:.0%} de l'effet hors de la rétine"
        print(f"  Carte {item['class']} ({item['why']}{outside}) : {item['file']}")
    if args.thresholds is not None and args.policy in POLICY_NOTES:
        print(f"  {POLICY_NOTES[args.policy]}")
    if maps_hidden(prediction) and args.thresholds is not None:
        missing = "décision suspendue"
    else:
        missing = "score seul (pas de seuil)" if args.thresholds is None else "pas de décision (preuve insuffisante)"
    print(f"  {SCORE_NOTE}")
    for name, finding in sorted(prediction.findings.items(), key=lambda kv: -kv[1]["probability"]):
        print(finding_line(name, finding, missing))
    if site is not None and "site_probability" in result["findings"].get("DR", {}):
        recaled = result["findings"]["DR"]["site_probability"]
        print(f"  Probabilité recalée sur le site ({site.site}) : {recaled:.3f} ; {site_decision_note(result)}")
    elif site is not None:
        print(f"  Probabilité recalée sur le site ({site.site}) non donnée : type d'image à vérifier")
    if (refer := result["findings"].get("DR", {}).get("referable")) is not None:
        print(
            f"  Grade ≥ 2 par image (exploratoire) : {refer['decision']} "
            f"(seuil effectif {refer['threshold']:.5g}, nominal {refer['nominal_threshold']:.5g}, "
            f"source {refer['threshold_source']})"
        )
    return result


def write_output(path: Path, provenance: dict, results: list, patient) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    export = {"schema": OUTPUT_SCHEMA, "provenance": provenance, "predictions": results}
    if patient is not None:
        export["patient_decision"] = patient
    path.write_text(json.dumps(export, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Résultats : {path}")


def main() -> None:
    safe_console()
    parser = build_parser()
    args = parser.parse_args()
    _load()
    check_args(parser, args)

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
        from src.pipeline.site_calibration import FINDING, SITE_PATIENT_NOTE, SiteCalibration

        if FINDING not in predictor.class_names:
            parser.error("--site-calibration : recalage du dépistage de la rétinopathie seulement")
        try:
            site = SiteCalibration(args.site_calibration, predictor.provenance["head_sha256"])
        except ValueError as error:
            parser.error(f"--site-calibration : {error}")
    lesions = None
    if args.explain is not None and LESION_MODEL.exists():
        lesions = LesionCells(LESION_MODEL)
        if predictor.backbone_name == "convnext" and GREEN_CHECKPOINT.exists():  # K1 : carte par Green
            predictor.attach_lesion_tokens(GREEN_CHECKPOINT)
        if (reason := lesions.incompatibility(predictor.tokens_provenance())) is not None:
            print(f"Seconde planche de --explain non produite : {reason}.")
            lesions = None
    extra = []
    provenance = run_provenance(args, predictor, site, lesions)
    referable = find_referable(predictor.provenance["head_sha256"])
    provenance["referable"] = None if referable is None else referable.provenance
    check = modality_router(args, provenance, extra)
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
        try:
            patient_rule = load_patient_rule(args.head, args.thresholds)
        except PatientRuleUnavailable as error:
            raise SystemExit(f"--patient-eyes : {error}") from None
        provenance["patient_decision"] = patient_rule.provenance
    review = None
    if args.review_band:
        review = load_review_band(args.head, args.thresholds)
        provenance["review_band"] = review.provenance
    results = []
    for image in args.images:
        results.append(
            process_image(image, args, predictor, (*extra, caution), check, quality, review, lesions, site, referable)
        )
    patient = None
    if patient_rule is not None:
        contents = [r["image_sha256"] for r in results if r.get("image_sha256")]
        if len(set(contents)) != len(contents):
            raise SystemExit("--patient-eyes : même image fournie plusieurs fois, décision suspendue")
        scores = [
            None
            if r["rejected"] or not r["quality"].get("usable") or r.get("modality") is None
            else r["findings"]["DR"]["probability"]
            for r in results
        ]
        flagged = [r.get("modality") is not None and not r["modality"].get("agrees", True) for r in results]
        patient = patient_rule.decide(args.patient_eyes, scores, flagged)
        if check is None:
            patient["warnings"].append("Type non vérifié. Décision patient indisponible.")
        if site is not None and site.threshold is not None:
            patient["warnings"].append(SITE_PATIENT_NOTE)
        print_patient(patient)
    print(f"\n{DISCLAIMER}")
    if args.out is not None:
        write_output(args.out, provenance, results, patient)
    if unreadable := sum("error" in r for r in results):
        raise SystemExit(f"{unreadable} image(s) non lue(s) sur {len(results)}")  # code de sortie 1


if __name__ == "__main__":
    main()
