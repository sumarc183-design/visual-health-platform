#!/usr/bin/env python3
"""Dépistage de la rétinopathie par patient (deux yeux), selon le plan figé (CPU).

Plan : `docs/plans/depistage_par_patient.md` (empreinte 42079e1), validé par le tuteur au
Point du 25 novembre 2026, avant tout calcul. Rien n'est réglé ici après lecture.

Règles comparées (score de l'œil -> score du patient -> seuil) :
- A, référence : maximum des images -> maximum des yeux -> seuil actuel (par image) ;
- B, principale : moyenne des images -> maximum des yeux -> seuil choisi sur la validation
  EyePACS au niveau patient (`choose_threshold`, politique « sensitivity », cible 0,90) ;
- C, secondaire : maximum des images -> maximum des yeux -> seuil de B.

Données : scores déjà archivés de la tête servie `--dr-screening` (aucun nouvel embedding).
- seuil de B : validation EyePACS (20 %, coupée par patient, comme le 12 novembre), scores de
  la tête servie sur les embeddings Green 392 px locaux ; le script vérifie d'abord qu'au
  niveau image il redonne exactement le seuil archivé ;
- mesure principale : DeepDRiD (`results/confirmation_deepdrid.npz`, 500 patients) ;
- confirmation : Messidor-2 (`results/confirmation_messidor2.npz`, 874 patients).

Critères (DeepDRiD, IC à 95 % par bootstrap apparié sur les patients, 1 000 tirages, graine
42) : borne basse de l'écart de spécificité B - A > 0, et borne basse de la sensibilité de
B >= 0,80. Messidor-2 est rapportée sans critère.

Sortie : `results/dr_screening_patient.json` (totaux seulement, aucune donnée par image ni
par patient).

Exemple :
    python scripts/dr_screening_patient.py --embeddings embeddings
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.confirmation_external import CHECKPOINTS, SCREENING_HEAD, SCREENING_THRESHOLDS  # noqa: E402
from scripts.dr_screening_sensitivity import MODEL, TARGET  # noqa: E402
from scripts.green_analysis import cached, external_labels  # noqa: E402
from src.eval.decision import choose_threshold, decision_metrics  # noqa: E402
from src.eval.predictions import check_gap  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.served_head import load_served_head  # noqa: E402

PLAN = "docs/plans/depistage_par_patient.md (empreinte 42079e1, validé le 25 nov. 2026)"
SEED = 42
N_BOOT = 1000
CRITERION_SENSITIVITY = 0.80
TOLERANCE = 1e-6


def eye_table(patient: np.ndarray, eye: np.ndarray, p: np.ndarray, grade: np.ndarray) -> pd.DataFrame:
    """Une ligne par œil : moyenne et maximum des images, grade maximum."""
    frame = pd.DataFrame({"patient": patient, "eye": eye, "p": p, "grade": grade})
    return (
        frame.groupby(["patient", "eye"], sort=True)
        .agg(p_mean=("p", "mean"), p_max=("p", "max"), grade=("grade", "max"), n_images=("p", "size"))
        .reset_index()
    )


def patient_table(eyes: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par patient : maximum des yeux pour chaque score et pour le grade."""
    return (
        eyes.groupby("patient", sort=True)
        .agg(
            score_mean=("p_mean", "max"),
            score_max=("p_max", "max"),
            grade=("grade", "max"),
            n_eyes=("eye", "size"),
        )
        .reset_index()
    )


def rule_decisions(patients: pd.DataFrame, threshold_a: float, threshold_b: float) -> dict[str, np.ndarray]:
    """Décision « adresser » par patient pour chaque règle du plan."""
    return {
        "A": patients["score_max"].to_numpy() >= threshold_a,
        "B": patients["score_mean"].to_numpy() >= threshold_b,
        "C": patients["score_max"].to_numpy() >= threshold_b,
    }


def rates(y: np.ndarray, decided: np.ndarray) -> tuple[float, float]:
    """Sensibilité et spécificité (NaN si une classe manque)."""
    pos, neg = y == 1, y == 0
    sens = float(decided[pos].mean()) if pos.any() else float("nan")
    spec = float((~decided[neg]).mean()) if neg.any() else float("nan")
    return sens, spec


def summary(y: np.ndarray, decided: np.ndarray, grade: np.ndarray) -> dict:
    """Mesures rapportées pour une règle, sur une base."""
    m = decision_metrics(y, decided.astype(float), 0.5)
    m.pop("threshold")
    m.pop("f1")
    m["referred_per_100"] = float(100 * decided.mean())
    referable = grade >= 2
    m["referable_sensitivity"] = float(decided[referable].mean()) if referable.any() else None
    m["n_referable"] = int(referable.sum())
    return m


def paired_bootstrap(y: np.ndarray, decisions: dict[str, np.ndarray], seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    """IC à 95 % par tirage avec remise des patients, les mêmes tirages pour toutes les règles."""
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = {"spec_diff_B_minus_A": [], "sens_B": [], "spec_B": [], "sens_A": [], "spec_A": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sens_a, spec_a = rates(y[idx], decisions["A"][idx])
        sens_b, spec_b = rates(y[idx], decisions["B"][idx])
        draws["spec_diff_B_minus_A"].append(spec_b - spec_a)
        draws["sens_B"].append(sens_b)
        draws["spec_B"].append(spec_b)
        draws["sens_A"].append(sens_a)
        draws["spec_A"].append(spec_a)
    return {k: np.nanpercentile(v, [2.5, 97.5]).tolist() for k, v in draws.items()}


def evaluate(patients: pd.DataFrame, threshold_a: float, threshold_b: float, with_bootstrap: bool) -> dict:
    y = (patients["grade"].to_numpy() >= 1).astype(int)
    grade = patients["grade"].to_numpy()
    decisions = rule_decisions(patients, threshold_a, threshold_b)
    sens_a, spec_a = rates(y, decisions["A"])
    sens_b, spec_b = rates(y, decisions["B"])
    report = {
        "n_patients": int(len(y)),
        "n_positive": int(y.sum()),
        "n_eyes": int(patients["n_eyes"].sum()),
        "rules": {name: summary(y, d, grade) for name, d in decisions.items()},
        "spec_diff_B_minus_A": spec_b - spec_a,
    }
    if with_bootstrap:
        report["ci95"] = paired_bootstrap(y, decisions)
    return report


def deepdrid_patients(snapshot: Path, good_quality_only: bool = False) -> pd.DataFrame:
    d = np.load(snapshot)
    keys, groups = d["keys"], d["groups"]
    keep = d["good_quality"] if good_quality_only else np.ones(len(keys), bool)
    # clé « deepdrid/<split>/<patient>_<l|r><n> » : l'œil est la lettre l ou r
    eye = np.array([k.rsplit("/", 1)[1].split("_")[1][0] for k in keys])
    if not set(eye) <= {"l", "r"}:
        raise ValueError("œil DeepDRiD illisible dans les clés")
    eyes = eye_table(groups[keep], eye[keep], d["p_dr_screening"][keep], d["grade"][keep])
    return patient_table(eyes)


def messidor_patients(snapshot: Path) -> pd.DataFrame:
    d = np.load(snapshot)
    # une image par œil : chaque clé est un œil, le groupe est l'examen du patient
    eyes = eye_table(d["groups"], d["keys"], d["p_dr_screening"], d["grade"])
    if (eyes["n_images"] != 1).any():
        raise ValueError("Messidor-2 : plus d'une image par œil")
    return patient_table(eyes)


def eyepacs_threshold(embeddings: Path, served, archived_threshold: float) -> tuple[float, dict]:
    """Seuil de B, choisi au niveau patient sur la validation EyePACS du 12 novembre."""
    eye = external_labels(embeddings, "eyepacs")
    X_eye = cached(embeddings, MODEL, "eyepacs", list(eye["key"]))
    y_eye = (eye["diagnosis"].to_numpy() >= 1).astype(np.float32)
    _, held = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X_eye, y_eye, groups=eye["group"]))
    p_val = served.probabilities(X_eye[held])[:, 0]
    image_threshold = choose_threshold(y_eye[held], p_val, "sensitivity", TARGET)
    check_gap(
        abs(image_threshold - archived_threshold),
        TOLERANCE,
        "la validation EyePACS ne redonne pas le seuil par image archivé",
    )
    side = eye["key"].iloc[held].str.rsplit("_", n=1).str[1].to_numpy()
    eyes = eye_table(
        eye["group"].iloc[held].astype(str).to_numpy(), side, p_val, eye["diagnosis"].iloc[held].to_numpy()
    )
    patients = patient_table(eyes)
    y_pat = (patients["grade"].to_numpy() >= 1).astype(int)
    threshold_b = choose_threshold(y_pat, patients["score_mean"].to_numpy(), "sensitivity", TARGET)
    info = {
        "n_images": int(len(held)),
        "n_patients": int(len(patients)),
        "n_positive_patients": int(y_pat.sum()),
        "image_threshold_reproduced": image_threshold,
        "patient_metrics_at_threshold_B": decision_metrics(y_pat, patients["score_mean"].to_numpy(), threshold_b),
    }
    return threshold_b, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--deepdrid", type=Path, default=Path("results/confirmation_deepdrid.npz"))
    parser.add_argument("--messidor2", type=Path, default=Path("results/confirmation_messidor2.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/dr_screening_patient.json"))
    args = parser.parse_args()

    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    threshold_a = served.thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"]
    threshold_b, eyepacs = eyepacs_threshold(args.embeddings, served, threshold_a)

    main_report = evaluate(deepdrid_patients(args.deepdrid), threshold_a, threshold_b, with_bootstrap=True)
    ci = main_report["ci95"]
    criteria = {
        "specificity_gain": {
            "value": main_report["spec_diff_B_minus_A"],
            "ci95": ci["spec_diff_B_minus_A"],
            "rule": "borne basse > 0",
            "met": bool(ci["spec_diff_B_minus_A"][0] > 0),
        },
        "sensitivity_B": {
            "value": main_report["rules"]["B"]["sensitivity"],
            "ci95": ci["sens_B"],
            "rule": f"borne basse >= {CRITERION_SENSITIVITY}",
            "met": bool(ci["sens_B"][0] >= CRITERION_SENSITIVITY),
        },
    }
    report = {
        "plan": PLAN,
        "run": run_info(),
        "served_head": served.identity,
        "threshold_A_image": threshold_a,
        "threshold_B_patient": threshold_b,
        "target_sensitivity": TARGET,
        "bootstrap": {"unit": "patient", "n_boot": N_BOOT, "seed": SEED, "paired": True},
        "eyepacs_validation": eyepacs,
        "deepdrid": main_report,
        "criteria": criteria,
        "criteria_met": all(c["met"] for c in criteria.values()),
        "deepdrid_good_quality_only": evaluate(
            deepdrid_patients(args.deepdrid, good_quality_only=True), threshold_a, threshold_b, with_bootstrap=False
        ),
        "messidor2": evaluate(messidor_patients(args.messidor2), threshold_a, threshold_b, with_bootstrap=True),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"seuil A (image) {threshold_a:.4f} ; seuil B (patient, EyePACS) {threshold_b:.4f}")
    for base in ("deepdrid", "messidor2"):
        for name, m in report[base]["rules"].items():
            print(
                f"{base:10s} {name} : sens {m['sensitivity']:.3f} spéc {m['specificity']:.3f} "
                f"adressés/100 {m['referred_per_100']:.1f}"
            )
    for name, c in criteria.items():
        print(f"critère {name} : {c['value']:.3f} IC {c['ci95'][0]:.3f} ; {c['ci95'][1]:.3f} -> {c['met']}")
    print("critères atteints" if report["criteria_met"] else "critères non atteints")


if __name__ == "__main__":
    main()
