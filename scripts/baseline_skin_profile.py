#!/usr/bin/env python3
"""Référence simple en peau : le profil du patient seul, sans image (CPU).

Plan : `docs/plans/references_simples.md` (empreinte 1e1c199), validé par le tuteur au
Point du 25 novembre 2026, avant tout calcul. Rien n'est réglé après lecture.

- Variables : âge approximatif, sexe, site anatomique (métadonnées officielles ISIC 2019),
  avec un indicateur pour chaque valeur manquante. L'âge est centré et réduit sur
  l'entraînement (mise à l'échelle, pas un réglage).
- Modèle : régression logistique multinomiale (8 classes), réglages par défaut de
  scikit-learn.
- Apprentissage : entraînement ISIC 2019 de la tête servie (même découpage) ; test officiel
  (6 191 images, sans « UNK »).
- Comparaison : tête peau servie (PanDerm, scores archivés du test,
  `results/panderm_snapshot_isic2019_test.npz`, local) contre le profil seul, AUROC macro,
  IC à 95 % par bootstrap apparié sur les images (1 000 tirages, graine 42).
- Critère : borne basse de l'écart tête servie - profil > 0.

DERM12345 n'est pas mesurée : ses métadonnées n'ont ni âge, ni sexe, ni site (vérifié à la
lecture de `metadata.csv`, avant le calcul).

Sortie : `results/baseline_skin_profile.json` (totaux seulement).

Exemple :
    python scripts/baseline_skin_profile.py --isic-root data/raw/isic2019
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.isic_dataset import CLASS_NAMES, ISIC2019Dataset  # noqa: E402
from src.eval.metrics import evaluate_multilabel, paired_bootstrap_diff  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402

PLAN = "docs/plans/references_simples.md (empreinte 1e1c199, validé le 25 nov. 2026)"
SEED = 42
N_BOOT = 1000


def profile_features(train: pd.DataFrame, other: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Matrices du profil (entraînement, autre jeu) : catégories et échelle apprises sur l'entraînement."""

    def encode(df: pd.DataFrame) -> pd.DataFrame:
        age = pd.to_numeric(df["age_approx"], errors="coerce")
        out = pd.DataFrame({"age": age, "age_missing": age.isna().astype(float)})
        for column in ("sex", "anatom_site_general"):
            values = df[column].where(df[column].notna(), "missing").astype(str)
            out = pd.concat([out, pd.get_dummies(values, prefix=column, dtype=float)], axis=1)
        return out

    a, b = encode(train), encode(other)
    columns = list(a.columns)
    b = b.reindex(columns=columns, fill_value=0.0)
    mean, std = a["age"].mean(), a["age"].std()
    for frame in (a, b):
        frame["age"] = ((frame["age"] - mean) / std).fillna(0.0)
    return a.to_numpy(np.float64), b.to_numpy(np.float64), columns


def profile_scores(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, dict]:
    X_train, X_test, columns = profile_features(train, test)
    y_train = train[CLASS_NAMES].to_numpy().argmax(axis=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = LogisticRegression().fit(X_train, y_train)
    proba = np.zeros((len(X_test), len(CLASS_NAMES)))
    proba[:, model.classes_] = model.predict_proba(X_test)
    info = {
        "features": columns,
        "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
        "n_iter": int(np.max(model.n_iter_)),
    }
    return proba, info


def missing_rates(df: pd.DataFrame) -> dict:
    return {c: float(df[c].isna().mean()) for c in ("age_approx", "sex", "anatom_site_general")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isic-root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=Path("results/panderm_snapshot_isic2019_test.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/baseline_skin_profile.json"))
    args = parser.parse_args()

    train = ISIC2019Dataset(args.isic_root, split="train").df
    test_ds = ISIC2019Dataset(args.isic_root, split="test")
    test = test_ds.df
    snap = np.load(args.snapshot)
    if list(snap["keys"]) != test_ds.image_keys:
        raise ValueError("l'instantané PanDerm ne suit pas l'ordre du test ISIC 2019")
    y = test[CLASS_NAMES].to_numpy(np.float32)
    if not np.array_equal(y, snap["targets"]):
        raise ValueError("étiquettes du test différentes de l'instantané PanDerm")
    served = snap["scores_P"]

    profile, info = profile_scores(train, test)
    groups = list(test_ds.groups)  # pas d'identifiant de lésion au test : une image = un groupe
    diff = paired_bootstrap_diff(y, profile, served, CLASS_NAMES, groups, n_boot=N_BOOT, seed=SEED)
    served_eval = evaluate_multilabel(y, served, CLASS_NAMES)
    profile_eval = evaluate_multilabel(y, profile, CLASS_NAMES)
    report = {
        "plan": PLAN,
        "run": run_info(),
        "train_images": len(train),
        "test_images": len(test),
        "missing_rate": {"train": missing_rates(train), "test": missing_rates(test)},
        "profile_model": {"type": "LogisticRegression (sklearn, réglages par défaut)", **info},
        "served_head_auroc_macro": served_eval["auroc_macro"],
        "profile_auroc_macro": profile_eval["auroc_macro"],
        "profile_auroc_per_class": profile_eval["auroc_per_class"],
        "served_head_auroc_per_class": served_eval["auroc_per_class"],
        "served_minus_profile": diff,
        "bootstrap": {"unit": "image", "n_boot": N_BOOT, "seed": SEED, "paired": True},
        "criterion": {
            "rule": "borne basse de l'écart tête servie - profil > 0",
            "met": bool(diff["macro"]["ci"][0] > 0),
        },
        "derm12345": "non mesurée : métadonnées sans âge, sexe ni site",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"tête servie {served_eval['auroc_macro']:.3f} ; profil seul {profile_eval['auroc_macro']:.3f}")
    m = diff["macro"]
    print(f"écart {m['diff']:+.3f} [{m['ci'][0]:+.3f} ; {m['ci'][1]:+.3f}] -> critère {report['criterion']['met']}")
    print("profil par classe :", {k: round(v, 3) for k, v in profile_eval["auroc_per_class"].items()})
    print("convergence :", info["converged"], info["n_iter"])


if __name__ == "__main__":
    main()
