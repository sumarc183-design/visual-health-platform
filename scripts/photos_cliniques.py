#!/usr/bin/env python3
"""Plan « photos cliniques et peau très foncée » (`docs/plans/photos_cliniques.md`).

Proposé le 30 novembre 2026. **Rien n'est calculé tant que le tuteur n'a pas validé le plan** :
le script refuse de tourner sans `--plan-valide AAAA-MM-JJ` (date de la validation), et refuse
de réécrire un résultat existant (passage unique).

Tête évaluée : la tête peau servie P (`heads/isic2019_panderm_head.pt`, PanDerm-Large figé,
apprise sur les dermoscopies d'ISIC 2019), appliquée telle quelle.

Étape `pad` (question 1, PAD-UFES-20, photos de smartphone, CC BY 4.0) :
- mêmes définitions que l'étude du 12 novembre (`scripts/pad_ufes20_skin.py`) : classes
  ACK → AK, SEK → BKL, NEV → NV, BCC, SCC, MEL ; score « cancer » = somme des probabilités de
  BCC, SCC et MEL ;
- référence : même tête linéaire (graine 42) apprise dans PAD-UFES-20 sur les mêmes
  représentations PanDerm, 5 plis groupés par patient (graine 0) ;
- quasi-doublons (cosinus >= 0,999) fusionnés avec les patients avant le découpage et le
  bootstrap ;
- critère : borne basse de l'IC à 95 % de l'écart transfert − référence (AUROC « cancer »)
  > −0,05.

Étape `ddi` (question 2, DDI, Stanford AIMI, accord d'usage de recherche) : AUROC « malin
contre bénin » de la tête P (même score « cancer ») par groupe de Fitzpatrick (I-II, III-IV,
V-VI) et écart V-VI − I-II, descriptif. DDI ne donne pas d'identifiant patient : une image
= un groupe, fusionné avec ses quasi-doublons. Aucune image ni étiquette n'est versionnée.

Exemple (après validation) :
    python scripts/photos_cliniques.py pad --plan-valide 2026-12-02 --root data/raw/pad_ufes20
    python scripts/photos_cliniques.py ddi --plan-valide 2026-12-02 --root data/raw/ddi
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.pad_ufes20_skin import CANCER, EVALUATED, cancer_score, targets  # noqa: E402
from scripts.train_modality_router_v2 import Item, embed  # noqa: E402
from src.data.isic_dataset import CLASS_NAMES, SKIN_TRANSFORM  # noqa: E402
from src.eval.duplicates import NEAR_DUPLICATE_COSINE, independent_groups  # noqa: E402
from src.eval.metrics import auroc_ci, bootstrap_auroc_ci, paired_bootstrap_diff  # noqa: E402
from src.eval.provenance import input_fingerprints, run_info  # noqa: E402
from src.models.classifier_head import fit_head, sigmoid_scores  # noqa: E402
from src.models.embedding_cache import EmbeddingCache, file_fingerprint  # noqa: E402
from src.models.timm_backbones import PANDERM_IMAGE_SIZE, PanDermBackbone  # noqa: E402
from src.pipeline.served_head import load_served_head  # noqa: E402

PLAN = "docs/plans/photos_cliniques.md"
HEAD = Path("heads/isic2019_panderm_head.pt")
CHECKPOINT = Path("third_party/panderm/panderm_large.pth")
CRITERION_GAP = -0.05
SEED, N_BOOT = 42, 1000
TONE_GROUPS = {12: "I-II", 34: "III-IV", 56: "V-VI"}


def transfer_scores(served, X: np.ndarray) -> np.ndarray:
    """Probabilités de la tête P, colonnes dans l'ordre de `EVALUATED`."""
    probs = served.probabilities(X)
    return probs[:, [CLASS_NAMES.index(c) for c in EVALUATED]]


def in_domain_scores(X: np.ndarray, y: np.ndarray, strata: np.ndarray, groups: list[str]) -> np.ndarray:
    """Référence : tête linéaire apprise dans la base, 5 plis groupés (graine 0)."""
    out = np.zeros_like(y)
    for fit, held_out in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, strata, groups=groups):
        with contextlib.redirect_stdout(io.StringIO()):
            head = fit_head(X[fit], y[fit], seed=SEED)
        out[held_out] = sigmoid_scores(head, X[held_out])
    return out


def cancer_gap(y: np.ndarray, transfer: np.ndarray, reference: np.ndarray, groups: list[str]) -> dict:
    """Écart apparié transfert − référence sur l'AUROC « cancer »."""
    y_c = y[:, [EVALUATED.index(c) for c in CANCER]].max(axis=1, keepdims=True)
    diff = paired_bootstrap_diff(
        y_c, cancer_score(reference)[:, None], cancer_score(transfer)[:, None], ["cancer"], groups, N_BOOT, SEED
    )
    return diff["cancer"]


def criterion_met(gap: dict) -> bool:
    """Critère de la question 1 : borne basse de l'IC de l'écart > −0,05."""
    return bool(gap["ci"][0] > CRITERION_GAP)


def group_difference(y: np.ndarray, p: np.ndarray, groups: list[str], a: np.ndarray, b: np.ndarray) -> dict:
    """Écart d'AUROC entre deux sous-ensembles indépendants (b − a), bootstrap par groupe."""
    rng = np.random.default_rng(SEED)
    labels = np.asarray(groups)

    def resample(mask):
        ids = np.unique(labels[mask])
        pick = rng.choice(ids, len(ids), replace=True)
        return np.concatenate([np.flatnonzero(mask & (labels == g)) for g in pick])

    point = roc_auc_score(y[b], p[b]) - roc_auc_score(y[a], p[a])
    draws = []
    for _ in range(N_BOOT):
        ia, ib = resample(a), resample(b)
        if len(np.unique(y[ia])) == 2 and len(np.unique(y[ib])) == 2:
            draws.append(roc_auc_score(y[ib], p[ib]) - roc_auc_score(y[ia], p[ia]))
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"difference": float(point), "ci95": [float(low), float(high)], "draws": len(draws)}


def ddi_table(root: Path) -> pd.DataFrame:
    """Métadonnées DDI : fichier, groupe de Fitzpatrick, malin ; refuse toute valeur inattendue."""
    meta = pd.read_csv(root / "ddi_metadata.csv")
    meta["tone"] = meta["skin_tone"].map(TONE_GROUPS)
    if meta["tone"].isna().any():
        raise ValueError(f"skin_tone inattendu : {sorted(set(meta.loc[meta['tone'].isna(), 'skin_tone']))}")
    # Le CSV livré par Stanford a `malignancy(malig=1)` (0/1) ; le chargeur des auteurs en dérive
    # `malignant`. On accepte les deux, et rien d'autre.
    column = "malignant" if "malignant" in meta else "malignancy(malig=1)"
    if column not in meta:
        raise ValueError("aucune colonne de malignité (malignant ou malignancy(malig=1))")
    malignant = meta[column].astype(str).str.strip().str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0})
    if malignant.isna().any():
        raise ValueError(f"colonne {column} inattendue")
    meta["malignant"] = malignant.astype(int)
    if meta["DDI_file"].duplicated().any():
        raise ValueError("fichiers DDI en double")
    return meta.sort_values("DDI_file").reset_index(drop=True)


def embed_images(keys: list[str], paths: list[Path], groups: list[str], cache_path: Path) -> np.ndarray:
    items = [
        Item(k, g, lambda p=p: Image.open(p), lambda p=p: file_fingerprint(p))
        for k, p, g in zip(keys, paths, groups, strict=True)
    ]
    meta = {
        "checkpoint_sha256": file_fingerprint(CHECKPOINT),
        "image_size": PANDERM_IMAGE_SIZE,
        "transform": SKIN_TRANSFORM,
    }
    return embed(items, PanDermBackbone(CHECKPOINT), EmbeddingCache(cache_path, meta=meta))


def run_pad(root: Path, cache: Path) -> dict:
    meta = pd.read_csv(root / "metadata.csv")
    paths = {p.name: p for p in root.rglob("*.png")}
    missing = set(meta["img_id"]) - set(paths)
    if missing:
        raise FileNotFoundError(f"{len(missing)} images PAD-UFES-20 absentes")
    keys = [f"pad_ufes20/{i}" for i in meta["img_id"]]
    X = embed_images(keys, [paths[i] for i in meta["img_id"]], list(meta["patient_id"]), cache)
    groups, n_pairs = independent_groups(X, list(meta["patient_id"]))
    served = load_served_head(HEAD, file_fingerprint(CHECKPOINT))
    y = targets(meta["diagnostic"])
    transfer = transfer_scores(served, X)
    reference = in_domain_scores(X, y, meta["diagnostic"].to_numpy(), groups)
    y_cancer = y[:, [EVALUATED.index(c) for c in CANCER]].max(axis=1)
    out = {
        "inputs": input_fingerprints({"head": HEAD, "checkpoint": CHECKPOINT, "metadata": meta, "embeddings": X}),
        "images": len(meta),
        "patients": int(meta["patient_id"].nunique()),
        "near_duplicate_pairs": n_pairs,
    }
    for name, p in (("transfer", transfer), ("in_domain", reference)):
        out[name] = {
            **bootstrap_auroc_ci(y, p, EVALUATED, groups),
            "cancer": auroc_ci(y_cancer, cancer_score(p), groups),
        }
    out["macro_gap"] = paired_bootstrap_diff(y, reference, transfer, EVALUATED, groups, N_BOOT, SEED)
    out["cancer_gap"] = cancer_gap(y, transfer, reference, groups)
    out["criterion"] = f"borne basse de l'écart transfert − référence (AUROC cancer) > {CRITERION_GAP}"
    out["criterion_met"] = criterion_met(out["cancer_gap"])
    return out


def run_ddi(root: Path, cache: Path) -> dict:
    meta = ddi_table(root)
    images = root / "images" if (root / "images").is_dir() else root  # disposition du chargeur des auteurs
    paths = [images / f for f in meta["DDI_file"]]
    absent = [p.name for p in paths if not p.is_file()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} images DDI absentes")
    keys = [f"ddi/{f}" for f in meta["DDI_file"]]
    X = embed_images(keys, paths, keys, cache)
    groups, n_pairs = independent_groups(X, keys)
    served = load_served_head(HEAD, file_fingerprint(CHECKPOINT))
    score = cancer_score(transfer_scores(served, X))
    y = meta["malignant"].to_numpy()
    tone = meta["tone"].to_numpy()
    out = {
        "inputs": input_fingerprints({"head": HEAD, "checkpoint": CHECKPOINT, "metadata": meta, "embeddings": X}),
        "images": len(meta),
        "near_duplicate_pairs": n_pairs,
        "by_tone": {},
    }
    for t in TONE_GROUPS.values():
        m = tone == t
        out["by_tone"][t] = {
            "images": int(m.sum()),
            "malignant": int(y[m].sum()),
            "auroc": auroc_ci(y[m], score[m], [g for g, k in zip(groups, m, strict=True) if k]),
        }
    out["all"] = auroc_ci(y, score, groups)
    out["v_vi_minus_i_ii"] = group_difference(y, score, groups, tone == "I-II", tone == "V-VI")
    out["criterion"] = "descriptif, sans critère de réussite"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["pad", "ddi"])
    parser.add_argument("--plan-valide", required=True, help="date de validation du plan par le tuteur (AAAA-MM-JJ)")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    validated = date.fromisoformat(args.plan_valide)
    if validated < date(2026, 11, 30):
        raise SystemExit("date de validation antérieure à la proposition du plan")
    out_path = Path(f"results/photos_cliniques_{args.step}.json")
    if out_path.exists():
        raise SystemExit(f"{out_path} existe déjà : passage unique, rien n'est réécrit")
    cache = Path(f"embeddings/{'pad_ufes20' if args.step == 'pad' else 'ddi'}_panderm_large.npz")
    result = run_pad(args.root, cache) if args.step == "pad" else run_ddi(args.root, cache)
    report = {
        "plan": f"{PLAN}, validé par le tuteur le {validated.isoformat()}",
        "head": str(HEAD),
        "near_duplicate_cosine": NEAR_DUPLICATE_COSINE,
        "run": run_info(),
        **result,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "run"}, ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()
