#!/usr/bin/env python3
"""Dépistage de la rétinopathie sur Jichi (Japon) : généralisation, seuil et calibration locaux (CPU).

Plan `docs/plans/jichi.md`, validé par Marc le 17 décembre 2026 avant toute lecture des stades image
par image. Mêmes mesures et mêmes critères que le plan BRSET, avec les fonctions de
`scripts/brset.py`. Le modèle et la tête servis ne changent pas ; seuls des totaux sont écrits.

    python scripts/jichi.py --embeddings-only            # représentations, sans lire les stades
    python scripts/jichi.py --plan-valide 2026-12-17     # passage unique
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.adaptation_fdr26 import split_patients  # noqa: E402
from scripts.brset import (  # noqa: E402
    SEED,
    calibration,
    compare_rules,
    count,
    patients_of,
    refer_from_stage_2,
    sample_size,
    served_screening,
    three_levels,
    verdicts,
)
from scripts.confirmation_external import (  # noqa: E402
    CHECKPOINTS,
    SCREENING_HEAD,
    SCREENING_THRESHOLDS,
    SIZES,
    embeddings,
)
from scripts.confirmation_fdr26 import near_duplicates  # noqa: E402
from src.eval.provenance import json_safe, run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.patient_decision import load_patient_rule  # noqa: E402
from src.pipeline.served_head import load_served_head  # noqa: E402

PLAN = "docs/plans/jichi.md"
PROPOSED = date(2026, 12, 17)
RESULT = Path("results/jichi.json")
IMAGES, EXPECTED_IMAGES, EXPECTED_PATIENTS = "images/dmr", 9939, 2740
STAGES = {"ndr": 0, "sdr": 1, "ppdr": 2, "pdr": 3}  # Davis modifié : absente, simple, préproliférante, proliférante
MAIN, FOUR_FIELDS = "Davis_grading_of_one_figure", "Davis_grading_of_concatenated_figures"
EYES = {"L": "G", "R": "D"}


def image_table(root: Path) -> pd.DataFrame:
    """Première photo de chaque œil, d'après les noms `patient_rang_œil.jpg` ; aucun stade n'est lu."""
    paths = sorted((root / IMAGES).glob("*.jpg"))
    parts = pd.Series([p.stem for p in paths], dtype=str).str.extract(r"^(\d+)_(\d+)_([LR])$")
    if parts.isna().any(axis=None):
        raise ValueError("nom de photo inattendu")
    table = pd.DataFrame(
        {
            "image_id": [p.name for p in paths],
            "path": [str(p) for p in paths],
            "key": ["jichi/" + p.stem for p in paths],
            "group": "jichi/" + parts[0],
            "rank": parts[1].astype(int),
            "eye": parts[2].map(EYES),
        }
    )
    if (len(table), table["group"].nunique()) != (EXPECTED_IMAGES, EXPECTED_PATIENTS):
        raise ValueError(f"{len(table)} photos et {table['group'].nunique()} patients : base incomplète")
    return table.sort_values(["group", "eye", "rank"]).drop_duplicates(["group", "eye"]).reset_index(drop=True)


def read_grades(root: Path, table: pd.DataFrame) -> pd.DataFrame:
    """Ajoute le stade de la photo (`grade`) et celui donné sur quatre champs (`grade_four_fields`)."""
    labels = pd.read_csv(root / IMAGES / "list.csv").set_index("Image")
    if labels.index.duplicated().any() or not labels[[MAIN, FOUR_FIELDS]].isin(list(STAGES)).all(axis=None):
        raise ValueError("photo en double ou stade inconnu")
    chosen = labels.loc[table["image_id"]]
    return table.assign(
        grade=chosen[MAIN].map(STAGES).to_numpy(), grade_four_fields=chosen[FOUR_FIELDS].map(STAGES).to_numpy()
    )


def structure(table: pd.DataFrame) -> dict:
    patients = table.groupby("group").agg(grade=("grade", "max"), eyes=("eye", "nunique"))
    return {
        "images": len(table),
        "patients": len(patients),
        "patients_with_one_eye": count(int((patients["eyes"] == 1).sum())),
        "images_per_stage": {s: count(int((table["grade"] == g).sum())) for s, g in STAGES.items()},
        "patients_per_worst_stage": {s: count(int((patients["grade"] == g).sum())) for s, g in STAGES.items()},
    }


def analyse(table: pd.DataFrame, p: np.ndarray, image_threshold: float, patient_threshold: float) -> dict:
    """Toutes les mesures du plan ; `table` ne contient que les photos retenues, doublons retirés."""
    table = table.reset_index(drop=True)
    grade, groups = table["grade"].to_numpy(), table["group"].to_numpy()
    tune, test = split_patients(groups, grade, SEED)
    tune_patients, test_patients = patients_of(table[tune], p[tune]), patients_of(table[test], p[test])
    main_result = served_screening(table, p, image_threshold)
    rules = compare_rules(tune_patients, test_patients, image_threshold, patient_threshold)
    one_site = np.full(len(table), "jichi")
    recalibration = calibration((grade >= 1).astype(int), p, groups, tune, test, one_site)
    recalibration.pop("ece_after_by_camera")  # un seul appareil
    four_fields = table.assign(grade=table["grade_four_fields"])
    return {
        "split": {"tune_patients": len(tune_patients), "test_patients": len(test_patients)},
        "1_served_screening": main_result,
        "2_false_alerts": rules,
        "3_calibration": recalibration,
        "verdicts": verdicts(main_result, rules, recalibration, int((test_patients["grade"] >= 1).sum())),
        "secondary": {
            "three_levels": three_levels(tune_patients, test_patients),
            "refer_from_stage_2": refer_from_stage_2(tune_patients, test_patients),
            "sample_size": sample_size(table, p, tune, test, test_patients),
            "served_screening_four_field_stage": served_screening(four_fields, p, image_threshold),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--embeddings-only", action="store_true", help="représentations seulement, aucun stade lu")
    mode.add_argument("--plan-valide", type=date.fromisoformat, help="date de validation du plan")
    parser.add_argument("--root", type=Path, default=Path("data/raw/jichi"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()
    if args.plan_valide and args.plan_valide < PROPOSED:
        raise SystemExit(f"--plan-valide doit être >= {PROPOSED}")
    if args.plan_valide and RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")

    table = image_table(args.root)
    X = embeddings(table, "green", args.embeddings / f"jichi_crop-mask_{SIZES['green']}_green.npz")
    if args.embeddings_only:
        print(f"{len(X)} représentations prêtes, aucun stade lu")
        return
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    image_threshold = served.thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"]
    patient_threshold = load_patient_rule(SCREENING_HEAD, SCREENING_THRESHOLDS).threshold
    with single_run(RESULT) as save:
        removed = near_duplicates(X, args.embeddings)
        keep = np.setdiff1d(np.arange(len(table)), removed)
        p = served.probabilities(X[keep])[:, 0]
        table = read_grades(args.root, table.iloc[keep])
        report = {
            "plan": f"{PLAN}, validé par Marc le {args.plan_valide}",
            "dataset": "Jichi (figshare 10.6084/m9.figshare.4879853.v1), première photo de chaque œil",
            "run": run_info(),
            "labels_fingerprint": file_fingerprint(args.root / IMAGES / "list.csv"),
            "served_head": served.identity,
            "removed_near_duplicates_of_training": len(removed),
            "structure": structure(table),
            **analyse(table, p, image_threshold, patient_threshold),
        }
        save(json_safe(report))
    print("verdicts :", report["verdicts"])
    print("pour 100 examens :", {k: v["per_100_exams"] for k, v in report["2_false_alerts"]["rules"].items()})


if __name__ == "__main__":
    main()
