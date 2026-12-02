"""Recalage isotonique des probabilités de rétinopathie sur IDRiD (plan `docs/plans/recalibration_isotonique.md`).

Passage unique, après le commit du plan et de ce script :

    python scripts/recalibration_isotonique.py --plan-accord AAAA-MM-JJ

IDRiD (prédictions de la tête servie archivées) : 30 % recalage / 70 % évaluation (graine 0),
régression isotonique (méthode principale) et Platt (comparaison), ECE à 15 classes d'égal
effectif avant et après, écart apparié (bootstrap images, 1 000 tirages, graine 42).
Critère : ECE après <= 0,05 et borne haute de l'écart < 0. Refuse de réécrire
`results/recalibration_isotonique.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.recalibration_site import ECE_BINS, MAX_ECE, THRESHOLDS, Platt, paired_ece_diff, split  # noqa: E402
from src.eval.decision import expected_calibration_error  # noqa: E402
from src.eval.provenance import input_fingerprints, run_info  # noqa: E402

PLAN = "docs/plans/recalibration_isotonique.md"
PROPOSED = date(2026, 12, 1)
BASE = Path("results/confirmation_idrid.npz")
RESULT = Path("results/recalibration_isotonique.json")


def isotonic(y: np.ndarray, p: np.ndarray) -> IsotonicRegression:
    return IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(p, y)


def evaluate(y: np.ndarray, p: np.ndarray, groups: np.ndarray, threshold: float) -> dict:
    calib, evaluation = split(groups)
    iso = isotonic(y[calib], p[calib])
    platt = Platt(y[calib], p[calib])
    before = p[evaluation]
    after_iso, after_platt = iso.predict(before), platt(before)
    ye, ge = y[evaluation], groups[evaluation]
    iso_threshold = float(iso.predict(np.array([threshold]))[0])
    changed = int(np.sum((before >= threshold) != (after_iso >= iso_threshold)))
    ece_before = expected_calibration_error(ye, before, ECE_BINS)
    out = {
        "images": {"calibration": int(len(calib)), "evaluation": int(len(evaluation))},
        "positives_evaluation": int(ye.sum()),
        "ece_before": ece_before,
        "isotonic": {
            "ece_after": expected_calibration_error(ye, after_iso, ECE_BINS),
            "ece_after_minus_before": paired_ece_diff(ye, before, after_iso, ge),
            "decisions_changed": changed,
        },
        "platt_comparison": {
            "ece_after": expected_calibration_error(ye, after_platt, ECE_BINS),
            "ece_after_minus_before": paired_ece_diff(ye, before, after_platt, ge),
        },
    }
    out["descriptive_only"] = bool(ece_before <= MAX_ECE)
    out["criterion_met"] = bool(
        not out["descriptive_only"]
        and out["isotonic"]["ece_after"] <= MAX_ECE
        and out["isotonic"]["ece_after_minus_before"]["ci"][1] < 0
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan-accord", required=True, help="date de l'accord (AAAA-MM-JJ)")
    args = parser.parse_args()
    if date.fromisoformat(args.plan_accord) < PROPOSED:
        raise SystemExit("date d'accord antérieure à la proposition du plan")
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")
    decision = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    threshold = decision["classes"]["DR"]["threshold_sensitivity"]["threshold"]
    with np.load(BASE) as d:
        y = (d["grade"] >= 1).astype(int)
        result = evaluate(y, d["p_dr_screening"].astype(np.float64), d["groups"], threshold)
    report = {
        "plan": f"{PLAN}, accord du {args.plan_accord}",
        "threshold_served": threshold,
        "run": run_info(),
        "inputs": input_fingerprints({"idrid": BASE, "thresholds": THRESHOLDS}),
        **result,
        "criterion": f"IDRiD : ECE isotonique <= {MAX_ECE} et borne haute de l'écart < 0",
    }
    RESULT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("run", "inputs")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
