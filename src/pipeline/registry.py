"""Registre des têtes servies : une entrée par usage de `predict.py`.

Point d'entrée unique pour savoir quelle tête, quel modèle figé et quels seuils sont servis,
pour quel type d'image et avec quelle politique de seuil. `predict.py` lit ses préréglages
ici ; `tests/test_registry.py` vérifie que chaque tête existe, que son type d'image est celui
déclaré et que ses seuils lui sont liés (`head_sha256`). Ajouter une modalité : voir
`docs/MODULARITE.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

GREEN_CHECKPOINT = Path("third_party/retfound_green/retfoundgreen_statedict.pth")
RETFOUND_CHECKPOINT = Path("third_party/retfound/checkpoints/RETFound_mae_natureCFP.pth")
PANDERM_CHECKPOINT = Path("third_party/panderm/panderm_large.pth")
K1_CHECKPOINT = Path("third_party/k1/k1_convnext_tiny.pt")  # réseau classique K1 (scripts/save_k1_head.py)


@dataclass(frozen=True)
class ServedHead:
    name: str
    modality: str  # "fundus" ou "dermoscopy" (MODALITIES de src/pipeline/inference.py)
    head: Path
    checkpoint: Path
    thresholds: Path
    policy: str  # politique de seuil retenue pour cette tête
    flag: str | None  # option de predict.py qui la sert (None : --head explicite)
    summary: str
    warning: str | None = None  # message affiché avec chaque prédiction
    status: str = "servi"  # "servi" (défaut d'une option), "sur demande" ou "local" (fichiers hors du dépôt)
    decided: str = ""  # décision ou plan qui l'a retenue
    extra: dict = field(default_factory=dict)

    def preset(self) -> dict:
        """Arguments que `predict.py` complète quand l'option est donnée."""
        return {"head": self.head, "checkpoint": self.checkpoint, "thresholds": self.thresholds, "policy": self.policy}


DERMOSCOPY_REQUIRED = (
    "Le modèle de peau n'est validé que sur des images de dermoscopie (dermatoscope, y compris "
    "fixé au téléphone). Sur des photos ordinaires, ses résultats ne sont pas fiables. Si l'image "
    "a été prise avec un dermatoscope, relancez avec --dermoscopie."
)

SKIN_WARNING = (
    "Aide en dermoscopie seulement : tête apprise sur des images de dermoscopie (ISIC 2019), "
    "non validée sur des photos de téléphone ni cliniquement."
)

DR_SCREENING_K1_WARNING = (
    "Dépistage de recherche, réseau classique (ConvNeXt-Tiny réentraîné), seuil fixé sur EyePACS pour ne pas "
    "manquer de cas : sur quatre bases externes, sensibilité par image ou par examen 0,91 à 0,99 et "
    "spécificité 0,56 à 0,83. Le seuil ne se transpose pas à tous les sites (au Paraguay, plus de fausses "
    "alertes que le modèle précédent) : le vérifier sur place. Seuil recommandé : celui-ci, qui manque le "
    "moins de cas. Un seuil propre au site réduit les fausses alertes mais manque plus de cas ; s'il est "
    "demandé, le valider avant activation sur d'autres patients du site (scripts/recaler_site.py)."
)

DR_SCREENING_WARNING = (
    "Dépistage de recherche, seuil réglé pour ne pas manquer de cas : sur les bases externes testées, "
    "environ une image sans rétinopathie sur deux déclenche une alerte (spécificité par image 0,41 à "
    "0,49). Le seuil ne se transpose pas à tous les sites (sensibilité 0,62 au Maroc, 0,76 au Japon), "
    "et un modèle classique réentraîné classe mieux sur des données japonaises (AUROC 0,906 contre 0,803)."
)

GLAUCOMA_WARNING = (
    "Démonstration locale, pas un dépistage : tête glaucome apprise sur AIROGS (RETFound), non "
    "distribuée. Critère de validation (borne basse de l'AUROC ≥ 0,80) atteint sur une base externe "
    "sur quatre : ODIR 0,849 ; non atteint sur PAPILA 0,828, HYGD 0,764 et Chákṣu 0,650. Le seuil ne "
    "se transpose pas (sensibilité 0,29 sur PAPILA, 0,24 sur Chákṣu)."
)

LOCAL_ONLY = (
    "--glaucoma : tête locale, non distribuée (clause « pas de modification » d'AIROGS). La "
    "construire sur ce poste avec scripts/save_glaucoma_head.py (tête et contrat du 27 nov. requis)."
)

REGISTRY: dict[str, ServedHead] = {
    entry.name: entry
    for entry in (
        ServedHead(
            name="dr_screening",
            modality="fundus",
            head=Path("heads/dr_screening_k1_head.pt"),
            checkpoint=K1_CHECKPOINT,
            thresholds=Path("results/decision_dr_screening_k1.json"),
            policy="sensitivity",
            flag="--dr-screening",
            warning=DR_SCREENING_K1_WARNING,
            summary="Dépistage de la rétinopathie diabétique (réseau classique K1, RFMiD + EyePACS)",
            decided=(
                "docs/REPONSE_DEMANDES_23_DEC.md, décision 1 : K1 à seuil fixé réduit les fausses alertes "
                "sur MMRDR, Jichi et SUSTech-SYSU (docs/plans/k1_depistage.md), pas au Paraguay, où il "
                "repère plus de cas (docs/plans/k1_paraguay.md) ; seuil fixé d'avance recommandé le "
                "30 décembre 2026"
            ),
        ),
        ServedHead(
            name="dr_screening_green",
            modality="fundus",
            head=Path("heads/dr_screening_green_head.pt"),
            checkpoint=GREEN_CHECKPOINT,
            thresholds=Path("results/decision_dr_screening.json"),
            policy="sensitivity",
            flag=None,
            warning=DR_SCREENING_WARNING,
            status="sur demande",
            summary="Dépistage précédent (Green figé, RFMiD + EyePACS), servi jusqu'au passage à K1",
            decided=(
                "scripts/dr_screening_sensitivity.py : critère atteint le 12 nov. 2026 sur DDR (base du "
                "pré-entraînement de Green) ; reconfirmé le 16 nov. sur Messidor-2, sensibilité 0,832 "
                "[0,802 ; 0,859], spécificité 0,41"
            ),
        ),
        ServedHead(
            name="skin",
            modality="dermoscopy",
            head=Path("heads/isic2019_panderm_head.pt"),
            checkpoint=PANDERM_CHECKPOINT,
            thresholds=Path("results/decision_isic2019_panderm.json"),
            policy="sensitivity",
            flag="--skin",
            summary="Lésions de la peau en dermoscopie, 8 classes (PanDerm, ISIC 2019)",
            warning=SKIN_WARNING,
            decided=(
                "décision du 20 nov. 2026 (scripts/save_panderm_skin_head.py) : PanDerm-Large "
                "appris sur ISIC 2019 seul (« P »), seuil « sensibilité » de la validation ISIC 2019"
            ),
        ),
        ServedHead(
            name="glaucoma",
            modality="fundus",
            head=Path("heads/glaucoma_retfound_head.pt"),
            checkpoint=RETFOUND_CHECKPOINT,
            thresholds=Path("results/decision_glaucoma.json"),
            policy="sensitivity",
            flag="--glaucoma",
            summary="Glaucome (RETFound, AIROGS) : 3e indication, démonstration locale",
            warning=GLAUCOMA_WARNING,
            status="local",
            decided=(
                "plan docs/plans/glaucome.md validé le 27 nov. 2026 : ODIR 0,849 [0,818 ; 0,880], critère "
                "atteint ; PAPILA 0,828, seuil non transposable ; présenté comme démonstration locale "
                "(décision du 7 déc.) tant que la clause ND d'AIROGS n'est pas tranchée"
            ),
        ),
        ServedHead(
            name="retina_rfmid",
            modality="fundus",
            head=Path("heads/rfmid_green_head.pt"),
            checkpoint=GREEN_CHECKPOINT,
            thresholds=Path("results/decision_rfmid_green.json"),
            policy="f1",
            flag=None,
            summary="Maladies de la rétine, 28 classes RFMiD (Green, modèle rétine par défaut)",
            status="sur demande",
            decided="Green modèle rétine par défaut (Messidor-2, DeepDRiD)",
        ),
        ServedHead(
            name="retina_odir",
            modality="fundus",
            head=Path("heads/odir_crop-mask_head.pt"),
            checkpoint=RETFOUND_CHECKPOINT,
            thresholds=Path("results/decision_odir.json"),
            policy="f1",
            flag=None,
            summary="8 catégories ODIR-5K (RETFound, prétraitement crop-mask)",
            status="sur demande",
        ),
    )
}


def head_warning(head: Path, modality: str) -> str | None:
    """Avertissement attaché à la tête chargée, qu'elle vienne d'une option ou de `--head` : celui
    de l'entrée du registre de même contenu ; à défaut, celui de la peau pour toute tête de dermoscopie."""
    from src.models.embedding_cache import file_fingerprint  # import local : la démo se charge sans torch

    loaded = file_fingerprint(head)
    for entry in REGISTRY.values():
        if entry.warning and entry.head.exists() and file_fingerprint(entry.head) == loaded:
            return entry.warning
    return SKIN_WARNING if modality == "dermoscopy" else None


def by_flag(flag: str) -> ServedHead:
    for entry in REGISTRY.values():
        if entry.flag == flag:
            return entry
    raise KeyError(flag)
