"""Tête « photo » multi-sources, une source laissée de côté (plan `docs/plans/tete_photo_multisources.md`).

Deux étapes :

    # 1. représentations PanDerm des photos cliniques de MILK10k (sans lire les étiquettes)
    python scripts/tete_photo_multisources.py representations --milk-root data/raw/milk10k
    # 2. analyse, passage unique
    python scripts/tete_photo_multisources.py analyse --plan-accord AAAA-MM-JJ \
        --pad-root data/raw/pad_ufes20 --milk-root data/raw/milk10k --ddi-root data/raw/ddi

Analyse : tâche malin contre bénin ; trois tours, apprentissage sur deux sources (85 / 15 %
par groupe, graine 0), seuil choisi sur la validation (sensibilité 0,90), test sur la source
laissée de côté. Critère : sur chacune des trois sources, AUROC >= 0,70 et borne basse de
l'IC > 0,60. Refuse de réécrire `results/tete_photo_multisources.json`.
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
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.doublons_inter_bases import cross_pairs  # noqa: E402
from scripts.photos_cliniques import TONE_GROUPS, embed_images  # noqa: E402
from scripts.tete_photo import evaluate, load_ddi, load_pad  # noqa: E402
from src.eval.decision import choose_threshold  # noqa: E402
from src.eval.duplicates import NEAR_DUPLICATE_COSINE, independent_groups  # noqa: E402
from src.eval.provenance import input_fingerprints, run_info  # noqa: E402
from src.models.classifier_head import fit_head, sigmoid_scores  # noqa: E402

PLAN = "docs/plans/tete_photo_multisources.md"
AGREED = date(2026, 12, 1)
SEED, SPLIT_SEED = 42, 0
VALIDATION_SHARE, TARGET_SENSITIVITY = 0.15, 0.90
MIN_AUROC, MIN_LOWER = 0.70, 0.60
MILK_CACHE = Path("embeddings/milk10k_clinical_panderm_large.npz")
RESULT = Path("results/tete_photo_multisources.json")
PAD_MALIGNANT = {"BCC", "SCC", "MEL"}
MILK_LABELS = {"Malignant": 1, "Benign": 0}  # « Indeterminate » retiré


def milk_clinical(root: Path) -> pd.DataFrame:
    """Photos cliniques en gros plan de MILK10k (une par lésion)."""
    meta = pd.read_csv(root / "metadata.csv")
    meta = meta[meta["image_type"].str.startswith("clinical")].reset_index(drop=True)
    if meta["lesion_id"].duplicated().any():
        raise ValueError("MILK10k : plusieurs photos cliniques pour une lésion")
    return meta


def milk_embeddings(root: Path, meta: pd.DataFrame) -> np.ndarray:
    paths = [root / "images" / f"{i}.jpg" for i in meta["isic_id"]]
    if absent := [p.name for p in paths if not p.is_file()]:
        raise FileNotFoundError(f"{len(absent)} photos MILK10k absentes")
    keys = [f"milk10k_clinical/{i}" for i in meta["isic_id"]]
    return embed_images(keys, paths, list(meta["lesion_id"]), MILK_CACHE)


def sources(pad, X_pad, milk, X_milk, ddi, X_ddi) -> dict:
    """Par source : représentations, étiquette malin (0/1), groupe de départ, phototype éventuel."""
    keep = milk["diagnosis_1"].isin(MILK_LABELS).to_numpy()
    return {
        "pad_ufes20": {
            "X": X_pad,
            "y": pad["diagnostic"].isin(PAD_MALIGNANT).to_numpy().astype(int),
            "groups": [f"pad/{p}" for p in pad["patient_id"]],
        },
        "milk10k_clinical": {
            "X": X_milk[keep],
            "y": milk.loc[keep, "diagnosis_1"].map(MILK_LABELS).to_numpy().astype(int),
            "groups": [f"milk/{lesion}" for lesion in milk.loc[keep, "lesion_id"]],
        },
        "ddi": {
            "X": X_ddi,
            "y": ddi["malignant"].to_numpy().astype(int),
            "groups": [f"ddi/{f}" for f in ddi["DDI_file"]],
            "tone": ddi["tone"].to_numpy(),
        },
    }


def criterion_met(test: dict) -> bool:
    return bool(test["auroc"] >= MIN_AUROC and test["ci"][0] > MIN_LOWER)


def one_round(src: dict, held_out: str) -> dict:
    train_names = [n for n in src if n != held_out]
    X_tr = np.concatenate([src[n]["X"] for n in train_names])
    y_tr = np.concatenate([src[n]["y"] for n in train_names])
    g_tr, pairs_tr = independent_groups(X_tr, sum((src[n]["groups"] for n in train_names), []))
    test = src[held_out]
    linked = sorted({i for i, _ in cross_pairs(test["X"], X_tr, NEAR_DUPLICATE_COSINE)})
    keep = np.setdiff1d(np.arange(len(test["y"])), linked)
    X_te, y_te = test["X"][keep], test["y"][keep]
    g_te, pairs_te = independent_groups(X_te, [test["groups"][i] for i in keep])

    idx = np.arange(len(y_tr))
    splitter = GroupShuffleSplit(1, test_size=VALIDATION_SHARE, random_state=SPLIT_SEED)
    fit, val = next(splitter.split(idx, groups=np.asarray(g_tr)))
    with contextlib.redirect_stdout(io.StringIO()):
        head = fit_head(X_tr[fit], y_tr[fit, None].astype(np.float32), seed=SEED)
    threshold = choose_threshold(
        y_tr[val], sigmoid_scores(head, X_tr[val])[:, 0], policy="sensitivity", target=TARGET_SENSITIVITY
    )
    p_te = sigmoid_scores(head, X_te)[:, 0]
    out = {
        "train_sources": train_names,
        "train_images": {"fit": int(len(fit)), "validation": int(len(val))},
        "train_near_duplicate_pairs": pairs_tr,
        "test_removed_linked_to_train": len(linked),
        "test_near_duplicate_pairs": pairs_te,
        "threshold": float(threshold),
        "test": evaluate(y_te, p_te, g_te, threshold),
    }
    out["criterion_met"] = criterion_met(out["test"])
    if "tone" in test:
        tone = test["tone"][keep]
        g = np.asarray(g_te)
        out["by_tone"] = {
            t: evaluate(y_te[tone == t], p_te[tone == t], list(g[tone == t]), threshold) for t in TONE_GROUPS.values()
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["representations", "analyse"])
    parser.add_argument("--plan-accord", help="date de l'accord du tuteur (AAAA-MM-JJ), étape analyse")
    parser.add_argument("--pad-root", type=Path)
    parser.add_argument("--milk-root", type=Path, required=True)
    parser.add_argument("--ddi-root", type=Path)
    args = parser.parse_args()
    milk = milk_clinical(args.milk_root)
    if args.step == "representations":
        X = milk_embeddings(args.milk_root, milk)
        print(f"{len(X)} représentations en cache : {MILK_CACHE}")
        return
    if not args.plan_accord or date.fromisoformat(args.plan_accord) < AGREED:
        raise SystemExit("--plan-accord manquant ou antérieur à la proposition du plan")
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")
    pad, X_pad = load_pad(args.pad_root)
    ddi, X_ddi = load_ddi(args.ddi_root)
    X_milk = milk_embeddings(args.milk_root, milk)
    src = sources(pad, X_pad, milk, X_milk, ddi, X_ddi)
    rounds = {name: one_round(src, name) for name in src}
    report = {
        "plan": f"{PLAN}, accord du tuteur le {args.plan_accord}",
        "near_duplicate_cosine": NEAR_DUPLICATE_COSINE,
        "run": run_info(),
        "inputs": input_fingerprints(
            {"pad": pad, "pad_embeddings": X_pad, "milk": milk, "milk_embeddings": X_milk}
            | {"ddi": ddi, "ddi_embeddings": X_ddi}
        ),
        "sources": {n: {"images": int(len(s["y"])), "malignant": int(s["y"].sum())} for n, s in src.items()},
        "rounds": rounds,
        "criterion": f"pour chaque source laissée de côté : AUROC >= {MIN_AUROC} et borne basse > {MIN_LOWER}",
        "criterion_met": all(r["criterion_met"] for r in rounds.values()),
    }
    RESULT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("run", "inputs")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
