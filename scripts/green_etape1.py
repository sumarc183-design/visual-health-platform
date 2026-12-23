#!/usr/bin/env python3
"""Plan `docs/plans/adaptation_green.md`, étape 1 (exploratoire) : G face à V et K1 sur les bases lues.

G (RETFound-Green entièrement adapté, appris sur Kaggle par `scripts/green_adapte.py`) est figé par
l'empreinte de son fichier avant toute mesure. Bases déjà lues : Messidor-2, DeepDRiD, IDRiD, FDR26 et
la moitié « test » de Jichi, mêmes images que l'étape 1 de la piste B. Par image : AUROC de V, K1 et G,
fausses alertes pour 100 images à sensibilité 0,90 (seuil lu sur chaque base, même méthode pour tous).

Règle fixée par le plan : gain moyen d'AUROC G − V d'au moins +0,02 sur les cinq bases ; sinon G
s'arrête là. L'écart moyen G − K1 est publié dans tous les cas, sans règle.

Avant la mesure, le script vérifie que V redonne les scores publiés (via `scripts/tete_riche.py`) et
que K1 est le modèle évalué sur Jichi. Les scores de G et de K1 sont calculés d'abord (sans lire les
stades), gardés hors du dépôt, puis la mesure est faite une seule fois.

    python scripts/green_etape1.py --g-dir <dossier de visual_health_g.zip extrait>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.confirmation_deepdrid import deepdrid_table  # noqa: E402
from scripts.confirmation_external import (  # noqa: E402
    CHECKPOINTS,
    SCREENING_HEAD,
    SCREENING_THRESHOLDS,
    idrid_table,
    load_served_head,
    messidor_table,
)
from scripts.confirmation_fdr26 import fdr26_table  # noqa: E402
from scripts.green_adapte import GreenAdapted  # noqa: E402
from scripts.tete_riche import BASES, at_sensitivity, development_bases  # noqa: E402
from scripts.valeur_ajoutee import jichi_split, load_images, load_k1  # noqa: E402
from src.data.fundus_preprocess import PREPROCESS_VERSION  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.embedding_cache import KNOWN_CHECKPOINTS, file_fingerprint  # noqa: E402

PLAN = "docs/plans/adaptation_green.md"
RESULT = Path("results/green_etape1.json")
WORK = Path("embeddings/green_adapte")  # hors dépôt : scores par image
K1_DIR = Path("embeddings/k1_k3")
K1_FINGERPRINT = "3ba3997dfb046538"  # K1 évalué sur Jichi le 20 décembre (plan)
K1_JICHI = Path("embeddings/valeur_ajoutee/k1.npz")  # ses scores du 20 décembre, moitié « test »
TOLERANCE = 1e-4
GAIN = 0.02
BATCH = 16
TABLES = {
    "messidor2": lambda: messidor_table(Path("data/raw/messidor2")),
    "deepdrid": lambda: deepdrid_table(Path("data/raw/deepdrid/regular_fundus_images")),
    "idrid": lambda: idrid_table(Path("data/raw/idrid_grading")),
    "fdr26": lambda: fdr26_table(Path("data/raw/fdr26")),
}


def load_g(directory: Path) -> tuple[torch.nn.Module, dict]:
    """G figé : contrat d'apprentissage vérifié, empreinte du fichier relevée."""
    path = directory / "g_green_adapte.pt"
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "backbone": "green",
        "checkpoint_sha256": KNOWN_CHECKPOINTS["green"],
        "image_size": 392,
        "preprocess": "crop-mask",
        "preprocess_version": PREPROCESS_VERSION,
    }
    if {k: artifact.get(k) for k in expected} != expected:
        raise ValueError("G appris avec une autre configuration que celle du plan")
    model = GreenAdapted(CHECKPOINTS["green"])
    model.load_state_dict(artifact["state_dict"])
    meta = {k: artifact[k] for k in ("lr", "best_epoch", "threshold")}
    return model.eval(), {"fingerprint": file_fingerprint(path), **meta}


def image_paths(jichi_root: Path) -> dict[str, tuple[np.ndarray, pd.Series]]:
    """(clés, chemins) par base, dans l'ordre des scores publiés de V."""
    out = {}
    for name in BASES:
        with np.load(f"results/confirmation_{name}.npz", allow_pickle=False) as f:
            keys = f["keys"]
        table = TABLES[name]().set_index("key")
        out[name] = (keys, table.loc[keys.tolist(), "path"].reset_index(drop=True))
    table, _, test = jichi_split(jichi_root)
    part = table[test].reset_index(drop=True)
    out["jichi_test"] = (part["key"].to_numpy(), part["path"])
    return out


@torch.inference_mode()
def model_scores(model: torch.nn.Module, paths: pd.Series) -> np.ndarray:
    """Probabilité « toute rétinopathie » ; images `crop-mask` 392 px, comme pour K1 sur Jichi."""
    parts = []
    for start in range(0, len(paths), BATCH):
        images = load_images(paths.iloc[start : start + BATCH]).float() / 255
        parts.append(torch.sigmoid(model(images))[:, 0].double().numpy())
    return np.concatenate(parts)


def cached_scores(name: str, which: str, fingerprint: str, model, keys: np.ndarray, paths: pd.Series) -> np.ndarray:
    """Scores gardés par base et par modèle : un calcul interrompu reprend à la base suivante."""
    path = WORK / f"{which}_{name}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            if str(f["fingerprint"]) == fingerprint and f["keys"].tolist() == keys.tolist():
                return f["p"]
        raise ValueError(f"{path} ne correspond pas au modèle ou aux images : le supprimer pour recalculer")
    p = model_scores(model, paths)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(path, keys=keys, p=p, fingerprint=np.array(fingerprint))
    print(f"  {which} {name} : {len(p)} images", flush=True)
    return p


def check_k1_on_jichi(model, keys: np.ndarray, paths: pd.Series, n: int = 32) -> None:
    """K1 doit redonner ses scores du 20 décembre sur les premières images de la moitié « test »."""
    with np.load(K1_JICHI, allow_pickle=False) as f:
        if f["keys"].tolist() != keys.tolist():
            raise ValueError("Jichi : images différentes de celles du rapport du 20 décembre")
        published = f["p"][:n]
    if np.max(np.abs(model_scores(model, paths.iloc[:n]) - published)) > TOLERANCE:
        raise ValueError("K1 ne redonne pas ses scores publiés sur Jichi")


def compare(y: np.ndarray, p: dict[str, np.ndarray]) -> dict:
    auroc = {k: float(roc_auc_score(y, v)) for k, v in p.items()}
    return {
        "images": int(len(y)),
        "with_dr": int(y.sum()),
        "auroc": {**auroc, "G_minus_V": auroc["G"] - auroc["V"], "G_minus_K1": auroc["G"] - auroc["K1"]},
        "at_sensitivity_0_90": {k: at_sensitivity(y, v) for k, v in p.items()},
    }


def mean_gap(bases: dict, key: str) -> float:
    return float(np.mean([b["auroc"][key] for b in bases.values()]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--g-dir", type=Path, required=True)
    parser.add_argument("--jichi-root", type=Path, default=Path("data/raw/jichi"))
    args = parser.parse_args()
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique")
    # Tout ce qui ne mesure rien est préparé et contrôlé avant la réservation.
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    reference = development_bases(served, args.jichi_root)  # V redonne les scores publiés
    if file_fingerprint(K1_DIR / "k1_convnext_tiny.pt") != K1_FINGERPRINT:
        raise ValueError("K1 n'est pas le modèle évalué sur Jichi")
    k1 = load_k1(K1_DIR)
    g, g_meta = load_g(args.g_dir)
    paths = image_paths(args.jichi_root)
    check_k1_on_jichi(k1, *paths["jichi_test"])
    scores = {}
    for name, (keys, files) in paths.items():
        if len(keys) != len(reference[name][1]):
            raise ValueError(f"{name} : images différentes de celles de V")
        scores[name] = {
            "K1": cached_scores(name, "k1", K1_FINGERPRINT, k1, keys, files),
            "G": cached_scores(name, "g", g_meta["fingerprint"], g, keys, files),
        }
    with single_run(RESULT) as save:
        measured = {name: compare(y, {"V": p_v, **scores[name]}) for name, (_, y, p_v) in reference.items()}
        gain = mean_gap(measured, "G_minus_V")
        save(
            {
                "plan": PLAN,
                "status": "exploratoire : bases déjà lues, aucune preuve",
                "run": run_info(),
                "g": g_meta,
                "k1_fingerprint": K1_FINGERPRINT,
                "bases": measured,
                "mean_auroc_gain_G_minus_V": gain,
                "mean_auroc_gap_G_minus_K1": mean_gap(measured, "G_minus_K1"),
                "rule": f"gain moyen d'AUROC G − V ≥ +{GAIN}",
                "rule_met": gain >= GAIN,
            }
        )
    print(json.dumps({k: v["auroc"] for k, v in measured.items()}, indent=1))
    print("règle atteinte :", gain >= GAIN)


if __name__ == "__main__":
    main()
