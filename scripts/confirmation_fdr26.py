#!/usr/bin/env python3
"""Validation externe du dépistage sur FDR26 (CHU Mohammed VI, Oujda, Maroc), CPU.

Plan `docs/plans/fdr26.md`, proposé et validé par le tuteur le 7 décembre 2026, avant tout
calcul d'embedding sur FDR26. Seuls la structure des fichiers et le décompte des stades
avaient été lus : 3 000 images, 1 918 patients (8 premiers caractères de `image_id`),
stades ALFEDIAM 0 à 4 : 505 / 701 / 583 / 632 / 579.

Mesures, identiques à DeepDRiD (`confirmation_deepdrid.py`) :
1. Principal — dépistage (tête et seuil servis par `predict.py --dr-screening`, inchangés) :
   sensibilité « toute rétinopathie » (stade >= 1), IC sur les patients ; critère : borne
   basse >= 0,80. Rapportés : spécificité, VPP (non interprétable, prévalence enrichie),
   sensibilité « à adresser » (stade >= 2).
2. Secondaire — tête « rétinopathie » apprise sur l'entraînement RFMiD pour chaque modèle ;
   écart d'AUROC Green − RETFound, bootstrap apparié sur les patients ; critère : borne basse > 0.
3. Descriptifs : dépistage par type de diabète, sexe et tranche d'âge.
Contrôle : images presque identiques (cosinus Green >= 0,999) à une image RFMiD ou EyePACS
du cache (bases d'apprentissage des têtes) retirées, leur nombre publié.
Passage unique : refuse de réécrire le rapport.

    python scripts/confirmation_fdr26.py --plan-valide 2026-12-07 --root data/raw/fdr26 \\
        --rfmid-root data/raw/rfmid --embeddings embeddings
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.confirmation_deepdrid import measures  # noqa: E402
from scripts.confirmation_external import (  # noqa: E402
    CACHE_MODEL,
    CHECKPOINTS,
    CRITERION_SENSITIVITY,
    SCREENING_HEAD,
    SCREENING_THRESHOLDS,
    SIZES,
    embeddings,
    file_fingerprint_text,
    screening,
)
from scripts.doublons_inter_bases import cross_pairs  # noqa: E402
from scripts.external_validation import quiet_scores  # noqa: E402
from scripts.green_analysis import cached  # noqa: E402
from scripts.robustness_checks import load  # noqa: E402
from src.eval.duplicates import NEAR_DUPLICATE_COSINE  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.served_head import load_served_head  # noqa: E402

PLAN = "docs/plans/fdr26.md"
PROPOSED = date(2026, 12, 7)
LABELS = "metadata_classification_DR.xlsx"
GREEN_REFERENCES = ("rfmid", "eyepacs")  # caches Green 392 des bases d'apprentissage des têtes
AGE_BINS = (0, 50, 65, 200)
MAX_MISSING = 1  # 2T2SALA702 absente de Fundus_FDR26.zip (plan, 7 déc.)


def fdr26_table(root: Path) -> pd.DataFrame:
    """Clé, chemin, stade, patient, sexe, âge et type de diabète des 3 000 images."""
    df = pd.read_excel(root / LABELS)
    df["image_id"] = df["image_id"].astype(str)
    if df["image_id"].duplicated().any() or not df["classe"].isin([0, 1, 2, 3, 4]).all():
        raise ValueError("FDR26 : image en double ou stade hors de 0 à 4")
    images = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")}
    missing = [i for i in df["image_id"] if i not in images]
    if len(missing) > MAX_MISSING:
        raise FileNotFoundError(f"{len(missing)} images FDR26 absentes, ex. {missing[:3]}")
    df = df[~df["image_id"].isin(missing)].copy()
    df.attrs["missing_images"] = missing
    df["path"] = df["image_id"].map(lambda i: str(images[i]))
    df["key"] = "fdr26/" + df["image_id"]
    df["group"] = "fdr26/" + df["image_id"].str[:-2]
    df["grade"] = df["classe"].astype(int)
    df["age_band"] = pd.cut(df["age"], AGE_BINS, right=False, labels=["<50", "50-64", ">=65"]).astype(str)
    return df[["key", "path", "grade", "group", "sexe", "age_band", "type_diabete"]]


def near_duplicates(X_green: np.ndarray, embeddings_dir: Path) -> list[int]:
    """Indices d'images FDR26 presque identiques à une image d'apprentissage des têtes."""
    linked = set()
    for name in GREEN_REFERENCES:
        with np.load(embeddings_dir / f"{name}_crop-mask_392_retfoundgreen_statedict.npz") as z:
            linked |= {i for i, _ in cross_pairs(X_green, z["X"], NEAR_DUPLICATE_COSINE)}
    return sorted(linked)


def subgroups(table: pd.DataFrame, y, p_screen, threshold, grade) -> dict:
    out = {}
    for column in ("type_diabete", "sexe", "age_band"):
        out[column] = {}
        for value in sorted(table[column].astype(str).unique()):
            m = (table[column].astype(str) == value).to_numpy()
            groups = list(table["group"][m])
            out[column][value] = {"images": int(m.sum()), **screening(y[m], p_screen[m], threshold, groups, grade[m])}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan-valide", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rfmid-root", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--out", type=Path, default=Path("results/confirmation_fdr26.json"))
    parser.add_argument("--snapshot", type=Path, default=Path("results/confirmation_fdr26.npz"))
    args = parser.parse_args()
    if date.fromisoformat(args.plan_valide) < PROPOSED:
        raise SystemExit(f"--plan-valide doit être >= {PROPOSED}")
    if args.out.exists():
        raise SystemExit(f"{args.out} existe déjà : passage unique, rien n'est réécrit")

    table = fdr26_table(args.root)
    missing = table.attrs["missing_images"]
    train, val = load("rfmid", args.rfmid_root, "train"), load("rfmid", args.rfmid_root, "val")
    X, p = {}, {}
    for model in ("green", "retfound"):
        X[model] = embeddings(table, model, args.embeddings / f"fdr26_crop-mask_{SIZES[model]}_{model}.npz")

    removed = near_duplicates(X["green"], args.embeddings)
    keep = np.setdiff1d(np.arange(len(table)), removed)
    removed_keys = list(table["key"].iloc[removed])
    table = table.iloc[keep].reset_index(drop=True)
    for model in ("retfound", "green"):
        X_tr = cached(args.embeddings, CACHE_MODEL[model], "rfmid", train.image_keys)
        X_val = cached(args.embeddings, CACHE_MODEL[model], "rfmid", val.image_keys)
        scores = quiet_scores(X_tr, train.df["DR"].to_numpy(np.float32)[:, None], np.vstack([X_val, X[model][keep]]))
        p[model] = scores[len(X_val) :]

    grade = table["grade"].to_numpy()
    y = (grade >= 1).astype(np.float32)
    groups = list(table["group"])
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    p_screen = served.probabilities(X["green"][keep])[:, 0]
    threshold = served.thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"]

    main_m = measures(y, grade, groups, p["retfound"], p["green"], p_screen, threshold)
    report = {
        "run": run_info(),
        "plan": f"{PLAN}, validé par le tuteur le {args.plan_valide}",
        "dataset": "fdr26 (zenodo 10.5281/zenodo.23101200, v3)",
        "labelled_images_missing_from_archive": missing,
        "removed_near_duplicates_of_training": removed_keys,
        "all_images": main_m,
        "subgroups_dr_screening": subgroups(table, y, p_screen, threshold, grade),
        "dr_screening_threshold": threshold,
        "dr_screening_identity": served.identity,
        "criteria": {
            "screening": {
                "sensitivity": main_m["dr_screening"]["sensitivity"],
                "lower_bound": main_m["dr_screening"]["sensitivity_ci"][0],
                "threshold": CRITERION_SENSITIVITY,
                "met": bool(main_m["dr_screening"]["sensitivity_ci"][0] >= CRITERION_SENSITIVITY),
            },
            "default_model": {
                "diff": main_m["green_minus_retfound"],
                "confirmed": bool(main_m["green_minus_retfound"]["ci"][0] > 0),
            },
        },
        "inputs": {
            "labels_fingerprint": file_fingerprint(args.root / LABELS),
            "images_list_fingerprint": file_fingerprint_text(
                "\n".join(f"{k}\t{g}\t{s}" for k, g, s in zip(table["key"], groups, grade, strict=True))
            ),
        },
        "local_snapshot": f"{args.snapshot.name} (clés, groupes, stades, scores ; local, non versionné)",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    np.savez(
        args.snapshot,
        keys=table["key"].to_numpy(str),
        groups=np.array(groups),
        grade=grade,
        p_retfound=p["retfound"],
        p_green=p["green"],
        p_dr_screening=p_screen,
    )
    s = main_m["dr_screening"]
    print(f"{main_m['images']} images, {main_m['groups']} patients, {len(removed)} retirées (doublons)")
    print(f"Green − RETFound : {main_m['green_minus_retfound']}")
    print(
        f"Dépistage : sensibilité {s['sensitivity']:.3f} {s['sensitivity_ci']}, spécificité {s['specificity']:.3f}, "
        f"à adresser {s['referable_sensitivity']:.3f}"
    )
    print("Critères :", report["criteria"])


if __name__ == "__main__":
    main()
