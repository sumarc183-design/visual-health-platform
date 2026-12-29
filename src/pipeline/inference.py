"""Prédiction sur une image nouvelle : même chaîne que l'entraînement.

contrôle qualité (fichier d'origine) -> prétraitement de la tête (`none` ou
`crop-mask`, taille d'image) -> normalisation du modèle -> modèle figé
(RETFound ou RETFound-Green, indiqué par la tête) -> tête -> probabilités ->
décision par maladie avec les seuils choisis sur la validation
(`scripts/decision_metrics.py`).

Outil de recherche : les décisions ne sont pas un diagnostic. Les maladies
marquées « preuve insuffisante » (moins de 10 cas en validation ou en test)
reçoivent une probabilité mais aucune décision.

Peau (tête `modality = "dermoscopy"` ; servie depuis le 20 nov. : PanDerm-Large,
`scripts/save_panderm_skin_head.py` ; historique : DINOv2-B, `scripts/save_skin_head.py`) : image au
petit côté 256 px puis recadrage 224 px ; contrôle qualité propre à la peau (flou au
centre, résolution : `check_skin_file`).

Une probabilité non finie ou hors de [0, 1], ou une tête aux poids non finis, arrête la
prédiction : aucune décision n'est rendue.

Localisation (`Predictor.explain`, `predict.py --explain`) : carte d'occlusion sur le modèle
servi, même méthode que la mesure IDRiD du 6 novembre (`src/explainability/occlusion.py` ;
carré de 1/7 du côté de l'image, pas de 1/14). Elle montre les zones dont le masquage fait
baisser le score d'une maladie : ce n'est pas une segmentation des lésions.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.data.fundus_preprocess import PREPROCESS_VERSION, load_fundus_image
from src.data.isic_dataset import SKIN_TRANSFORM, load_skin_image
from src.explainability.occlusion import fundus_mask, occlusion_map, outside_share
from src.models.classifier_head import (
    MultiLabelHead,
    check_finite_state_dict,
    contracts_match,
    head_contract,
    head_sha256,
)
from src.models.embedding_cache import file_fingerprint
from src.models.retfound_backbone import IMAGENET_MEAN, IMAGENET_STD, RETFoundBackbone
from src.models.retfound_green import RETFoundGreenBackbone
from src.models.timm_backbones import DINOv2Backbone, PanDermBackbone
from src.pipeline.quality_control import (
    DEFAULT_BLUR_THRESHOLD,
    DEFAULT_SKIN_BLUR_THRESHOLD,
    check_fundus_file,
    check_skin_file,
)

THRESHOLD_POLICIES = ("f1", "sensitivity")
BACKBONES = ("retfound", "green", "dinov2", "panderm", "convnext")  # convnext : réseau classique K1
DISCLAIMER = "Outil de recherche, non validé cliniquement : ces décisions ne sont pas un diagnostic."
# Audit du 7 déc. 2026 (P1) : la sortie de la tête n'est pas calibrée sur le site qui l'utilise.
SCORE_NOTE = (
    "Score du modèle (champ « probability » du JSON), non calibré sur ce site : ce n'est pas un risque individuel."
)
STATUSES = {
    "unreadable": "image non lue : aucun score (ce n'est pas un négatif)",
    "rejected": "qualité insuffisante : image refusée, aucun score (ce n'est pas un négatif)",
    "modality": "type d'image non pris en charge selon le routeur : à vérifier avant lecture",
    "review": "à revoir : score proche du seuil",
    "no_decision": "scores seuls, sans décision (ce n'est pas un négatif)",
    "analysed": "analysée",
}


@dataclass
class Prediction:
    image: str
    quality: dict
    findings: dict  # maladie -> {"probability", "threshold", "decision"}
    warnings: list[str] = field(default_factory=list)
    rejected: bool = False
    modality: dict | None = None  # avis du routeur (predict.py --modality-check)
    explanations: list[dict] | None = None  # cartes d'occlusion (predict.py --explain)
    image_sha256: str | None = None  # empreinte du contenu (predict.py), pas seulement le chemin
    error: str | None = None  # image non lue (predict.py) : raison, aucun score

    def status(self, review_band: dict | None = None) -> str:
        """Statut lisible : un refus ou une absence de décision n'est jamais un négatif."""
        if self.error is not None:
            return STATUSES["unreadable"]
        if self.rejected:
            return STATUSES["rejected"]
        if self.modality is not None and self.modality.get("available") is False:
            return "type d’image non vérifié, décision suspendue"
        if self.quality.get("usable") is False:
            return "qualité insuffisante, décision suspendue"
        if self.modality is not None and self.modality.get("agrees") is not True:
            return STATUSES["modality"]
        if review_band is not None and review_band.get("to_review"):
            return STATUSES["review"]
        if all(f.get("decision") is None for f in self.findings.values()):
            return STATUSES["no_decision"]
        return STATUSES["analysed"]

    def to_dict(self, review_band: dict | None = None) -> dict:
        out = {
            "image": self.image,
            "image_sha256": self.image_sha256,
            "status": self.status(review_band),
            "score_note": SCORE_NOTE,
            "rejected": self.rejected,
            "quality": self.quality,
            "findings": self.findings,
            "warnings": self.warnings,
            "disclaimer": DISCLAIMER,
        }
        if self.error is not None:
            out["error"] = self.error
        if self.modality is not None:
            out["modality"] = self.modality
        if self.explanations is not None:
            out["explanations"] = self.explanations
        if review_band is not None:
            out["review_band"] = review_band
        return out


class _Logits(nn.Module):
    """Images dans [0, 1] -> logits de la tête : ce que l'occlusion fait varier."""

    def __init__(self, predictor: Predictor):
        super().__init__()
        self.backbone, self.head = predictor.backbone, predictor.head
        self.mean, self.std = predictor.input_mean, predictor.input_std

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone((images - self.mean) / self.std))


MODALITIES = ("fundus", "dermoscopy")


def check_head_pipeline(head: dict) -> list[str]:
    """Contrôle la tête contre le prétraitement réellement exécuté, avant toute prédiction
    et avant les seuils (constat F3 de l'audit du 20 nov. 2026). Lève une erreur en cas
    d'incohérence ; renvoie les avertissements (tête historique sans transformation)."""
    modality = head.get("modality") or "fundus"
    preprocess = head.get("preprocess", "none")
    transform = head.get("transform")
    if modality not in MODALITIES:
        raise ValueError(f"Type d'image {modality!r} inconnu, attendu parmi {MODALITIES}")
    if (modality == "dermoscopy") != (preprocess == "skin"):
        raise ValueError(f"Tête incohérente : type d'image {modality!r} avec le prétraitement {preprocess!r}.")
    if modality == "fundus":
        if transform is not None:
            raise ValueError(f"Tête fond d'œil avec une transformation peau déclarée ({transform!r}).")
        return []
    if transform is None:
        return ["Tête peau sans identité de transformation (historique) : transformation actuelle supposée."]
    if transform != SKIN_TRANSFORM:
        raise ValueError(
            f"La tête a été apprise avec la transformation peau {transform!r}, le code applique "
            f"{SKIN_TRANSFORM!r} : les images ne seraient pas préparées de la même façon."
        )
    return []


def load_thresholds(
    path: str | Path,
    class_names: list[str],
    policy: str,
    head: dict | None = None,
    allow_unverified: bool = False,
) -> tuple[dict, bool]:
    """Seuils par maladie d'un fichier results/decision_<dataset>.json. None =
    pas de décision (preuve insuffisante, ou aucun positif en validation).

    `head` : tête chargée (state_dict, class_names, image_size...). Le fichier
    doit porter l'identité exacte de la tête qui a produit ses prédictions
    (`head_sha256`) et le même contrat (modèle, prétraitement, taille, classes) :
    une autre tête est refusée, même de mêmes classes et de même sonde. Fichier
    sans identité (historique) : refusé, sauf `allow_unverified`.
    Renvoie (seuils, compatibilité vérifiée)."""
    if policy not in THRESHOLD_POLICIES:
        raise ValueError(f"politique de seuil {policy!r} inconnue, choisir parmi {THRESHOLD_POLICIES}")
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Les seuils ({path}) ne sont pas un JSON lisible : {error}") from error
    classes = report.get("classes") if isinstance(report, dict) else None
    if not isinstance(classes, dict):
        raise ValueError(f"Les seuils ({path}) n'ont pas de section « classes » : fichier incomplet.")
    if list(classes) != list(class_names):
        raise ValueError(
            f"Les seuils ({path}) ne portent pas sur les mêmes classes que la tête : "
            f"{list(classes)[:4]}... contre {list(class_names)[:4]}..."
        )
    stored = report.get("head_sha256")
    if stored is None or head is None:
        if not allow_unverified:
            raise ValueError(
                f"Les seuils ({path}) ne sont pas liés à une tête (pas de « head_sha256 ») : compatibilité "
                "invérifiable. Regénérer les seuils avec scripts/decision_metrics.py --head --embeddings, ou "
                "accepter explicitement (--allow-unverified-thresholds)."
            )
        verified = False
    elif stored != head_sha256(head["state_dict"]):
        raise ValueError(f"Les seuils ({path}) ont été calculés pour une autre tête que celle chargée.")
    elif not contracts_match(report.get("head_contract"), head_contract(head)):
        raise ValueError(
            f"Les seuils ({path}) supposent une autre chaîne : {report.get('head_contract')} "
            f"contre {head_contract(head)}."
        )
    else:
        verified = True
    thresholds = {}
    for name, entry in classes.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("insufficient_evidence"), bool):
            raise ValueError(f"Seuils ({path}) incomplets pour {name} : « insufficient_evidence » manquant.")
        decided = entry.get(f"threshold_{policy}")
        if decided is not None and not (isinstance(decided, dict) and "threshold" in decided):
            raise ValueError(f"Seuils ({path}) incomplets pour {name} : « threshold » manquant.")
        value = None if entry["insufficient_evidence"] or decided is None else decided["threshold"]
        numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
        if value is not None and not (numeric and math.isfinite(value) and 0.0 <= value <= 1.0):
            raise ValueError(f"Seuil invalide pour {name} : {value!r} (attendu un nombre entre 0 et 1)")
        thresholds[name] = value
    return thresholds, verified


class Predictor:
    def __init__(
        self,
        head_path: str | Path,
        checkpoint_path: str | Path,
        thresholds_path: str | Path | None = None,
        policy: str = "f1",
        device: str = "cpu",
        trust_checkpoint: bool | None = None,
        blur_threshold: float | None = None,
        allow_unverified_thresholds: bool = False,
    ):
        head_ckpt = torch.load(head_path, map_location="cpu", weights_only=True)
        self.backbone_name = head_ckpt.get("backbone", "retfound")  # têtes historiques : RETFound
        if self.backbone_name not in BACKBONES:
            raise ValueError(f"Modèle {self.backbone_name!r} inconnu, attendu parmi {BACKBONES}")
        pipeline_warnings = check_head_pipeline(head_ckpt)
        self.class_names = list(head_ckpt["class_names"])
        self.image_size = head_ckpt["image_size"]
        self.preprocess = head_ckpt.get("preprocess", "none")
        self.modality = head_ckpt.get("modality") or "fundus"
        if blur_threshold is None:  # seuil calibré pour le type d'image de la tête
            blur_threshold = DEFAULT_SKIN_BLUR_THRESHOLD if self.modality == "dermoscopy" else DEFAULT_BLUR_THRESHOLD
        self.blur_threshold = blur_threshold
        self.device = device
        self.warnings: list[str] = list(pipeline_warnings)

        expected_version = head_ckpt.get("preprocess_version")
        if expected_version is None:
            self.warnings.append("Tête sauvegardée sans version de prétraitement : version actuelle supposée.")
        elif expected_version != PREPROCESS_VERSION:
            raise ValueError(
                f"La tête a été entraînée avec le prétraitement v{expected_version}, le code est en "
                f"v{PREPROCESS_VERSION} : les images ne seraient pas préparées de la même façon."
            )
        expected_checkpoint = head_ckpt.get("checkpoint_sha256")
        checkpoint_sha256 = file_fingerprint(checkpoint_path)
        if expected_checkpoint is None:
            self.warnings.append("Tête sauvegardée sans empreinte du checkpoint : compatibilité non vérifiée.")
        elif expected_checkpoint != checkpoint_sha256:
            raise ValueError(
                f"Le checkpoint ({self.backbone_name}) n'est pas celui avec lequel la tête a été entraînée."
            )

        if thresholds_path is not None:
            self.thresholds, verified = load_thresholds(
                thresholds_path,
                self.class_names,
                policy,
                head=head_ckpt,
                allow_unverified=allow_unverified_thresholds,
            )
            if not verified:
                self.warnings.append("Seuils non liés à cette tête (fichier historique) : compatibilité non vérifiée.")
        else:
            self.thresholds = dict.fromkeys(self.class_names)
            self.warnings.append("Aucun fichier de seuils : scores seuls, sans décision.")

        if self.backbone_name == "green":
            backbone = RETFoundGreenBackbone(checkpoint_path, img_size=self.image_size)
        elif self.backbone_name == "dinov2":
            backbone = DINOv2Backbone(checkpoint_path, img_size=self.image_size)
        elif self.backbone_name == "panderm":
            backbone = PanDermBackbone(checkpoint_path, img_size=self.image_size)
        elif self.backbone_name == "convnext":
            from src.models.convnext_backbone import ConvNeXtBackbone

            backbone = ConvNeXtBackbone(checkpoint_path, img_size=self.image_size)
        else:
            backbone = RETFoundBackbone(
                checkpoint_path, img_size=self.image_size, embedding_dim=1024, trust_checkpoint=trust_checkpoint
            )
        self.backbone = backbone.to(device)
        self.input_mean = getattr(backbone, "input_mean", IMAGENET_MEAN).to(device)
        self.input_std = getattr(backbone, "input_std", IMAGENET_STD).to(device)
        self.head = MultiLabelHead(embedding_dim=backbone.embedding_dim, num_classes=len(self.class_names))
        check_finite_state_dict(head_ckpt["state_dict"], str(head_path))
        self.head.load_state_dict(head_ckpt["state_dict"])
        self.head.to(device).eval()
        # Constat N3 (audit du 23 nov.) : de quoi attribuer un export à la chaîne qui l'a produit.
        self.provenance = {
            "head": str(head_path),
            # Deux empreintes distinctes (audit du 18 déc.) : le fichier (16 caractères) et les poids,
            # la seconde étant celle à laquelle les seuils sont liés.
            "head_file_sha256": file_fingerprint(head_path),
            "head_sha256": head_sha256(head_ckpt["state_dict"]),
            "backbone": self.backbone_name,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "thresholds": None if thresholds_path is None else str(thresholds_path),
            "thresholds_sha256": None if thresholds_path is None else file_fingerprint(thresholds_path),
            "policy": policy if thresholds_path is not None else None,
            "modality": self.modality,
            "preprocess": self.preprocess,
            "preprocess_version": PREPROCESS_VERSION,
            "transform": head_ckpt.get("transform"),
            "image_size": self.image_size,
            "blur_threshold": self.blur_threshold,
        }

    def image_tensor(self, image_path: str | Path) -> torch.Tensor:
        """Image préparée comme pour la tête, (3, H, W) dans [0, 1], avant normalisation."""
        if self.modality == "dermoscopy":
            return load_skin_image(image_path, self.image_size)
        return load_fundus_image(image_path, self.image_size, self.preprocess)

    @torch.no_grad()
    def explain(self, image_path: str | Path, class_name: str, batch_size: int = 16, should_stop=None) -> dict:
        """Carte d'occlusion (H, W) d'une maladie : chute moyenne du logit quand chaque pixel
        est caché (positif = zone utile à la prédiction), logit d'origine et, pour un fond
        d'œil, part de l'effet positif hors du champ rétinien (raccourci possible)."""
        if class_name not in self.class_names:
            raise ValueError(f"maladie {class_name!r} absente de la tête")
        image = self.image_tensor(image_path)
        patch, stride = max(1, self.image_size // 7), max(1, self.image_size // 14)
        heat, logit = occlusion_map(
            _Logits(self),
            image,
            self.class_names.index(class_name),
            patch=patch,
            stride=stride,
            batch_size=batch_size,
            should_stop=should_stop,
        )
        if not np.isfinite(heat).all() or not math.isfinite(logit):
            raise ValueError(f"{image_path} : carte d'occlusion non finie")
        out = {"heat": heat, "image": image, "logit": logit, "patch": patch, "stride": stride}
        if self.modality != "dermoscopy":
            out["outside_retina_share"] = outside_share(heat, fundus_mask(image).numpy())
        return out

    def attach_lesion_tokens(self, checkpoint_path: str | Path) -> None:
        """Dépistage servi par un autre modèle que Green (K1) : RETFound-Green figé, chargé à part,
        donne les tokens de la carte des lésions, sur la même image préparée (fond d'œil seulement)."""
        if self.modality != "fundus" or self.backbone_name == "green":
            return
        green = RETFoundGreenBackbone(checkpoint_path, img_size=self.image_size).to(self.device)
        self._lesion_tokens = green
        self._lesion_provenance = {
            "backbone": "green",
            "modality": self.modality,
            "image_size": self.image_size,
            "checkpoint_sha256": file_fingerprint(checkpoint_path),
        }

    def tokens_provenance(self) -> dict:
        """Modèle qui donne les tokens de patch (contrôlé par `LesionCells.incompatibility`)."""
        return getattr(self, "_lesion_provenance", self.provenance)

    @torch.no_grad()
    def patch_tokens(self, image_path: str | Path) -> tuple[np.ndarray, torch.Tensor]:
        """Tokens de patch (T, D) de RETFound-Green (servi, ou chargé à part pour K1) et image préparée."""
        green = self.backbone if self.backbone_name == "green" else getattr(self, "_lesion_tokens", None)
        if green is None:
            raise ValueError("tokens de patch : RETFound-Green seulement")
        image = self.image_tensor(image_path)
        x = (image.unsqueeze(0).to(self.device) - green.input_mean.to(self.device)) / green.input_std.to(self.device)
        vit = green.backbone
        return vit.forward_features(x)[0, vit.num_prefix_tokens :].cpu().numpy(), image

    @torch.no_grad()
    def probabilities(self, image_path: str | Path) -> torch.Tensor:
        image = self.image_tensor(image_path).unsqueeze(0).to(self.device)
        image = (image - self.input_mean) / self.input_std
        return torch.sigmoid(self.head(self.backbone(image)))[0].cpu()

    def predict(self, image_path: str | Path, reject_unusable: bool = False) -> Prediction:
        """Contrôle qualité d'abord ; avec `reject_unusable`, une image qui
        échoue n'est pas passée dans le modèle (`rejected`, aucune décision).
        Peau : contrôle propre à la peau (flou au centre, résolution)."""
        check = check_skin_file if self.modality == "dermoscopy" else check_fundus_file
        report = check(image_path, blur_threshold=self.blur_threshold)
        quality = {"usable": report.is_usable, "blur_score": report.blur_score, "reasons": report.reasons}
        warnings = list(self.warnings)
        if not report.is_usable:
            if reject_unusable:
                return Prediction(image=str(image_path), quality=quality, findings={}, warnings=warnings, rejected=True)
            reasons = " ; ".join(report.reasons)
            warnings.append(f"Contrôle qualité : {reasons}. Résultat à interpréter avec prudence.")
        return self._decide(image_path, quality, warnings)

    def _decide(self, image_path: str | Path, quality: dict, warnings: list[str]) -> Prediction:
        probabilities = self.probabilities(image_path)
        if probabilities.shape != (len(self.class_names),) or not torch.isfinite(probabilities).all():
            # NaN >= seuil vaut faux : sans ce contrôle, une sortie invalide deviendrait « négatif »
            raise ValueError(f"{image_path} : probabilités non finies ou de forme {tuple(probabilities.shape)}")
        if probabilities.min() < 0 or probabilities.max() > 1:
            raise ValueError(f"{image_path} : probabilités hors de [0, 1]")
        findings = {}
        for name, probability in zip(self.class_names, probabilities.tolist(), strict=True):
            threshold = self.thresholds[name]
            findings[name] = {
                "probability": probability,
                "threshold": threshold,
                "decision": None if threshold is None else ("positif" if probability >= threshold else "négatif"),
            }
        return Prediction(
            image=str(image_path),
            quality=quality,
            findings=findings,
            warnings=warnings,
        )
