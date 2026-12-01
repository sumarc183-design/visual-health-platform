"""Recalage des probabilités de rétinopathie sur un nouveau site (plan `docs/plans/recalibration_site.md`).

Passage unique, après validation du plan par le tuteur :

    python scripts/recalibration_site.py --plan-valide AAAA-MM-JJ

Dans DeepDRiD et Messidor-2 (prédictions de la tête servie déjà archivées) : découpage par
patient 30 % recalage / 70 % évaluation (graine 0), recalage de Platt sur le logit du score,
ECE à 15 classes d'égal effectif avant et après, écart apparié (bootstrap patients, 1 000
tirages, graine 42), effectif nécessaire (25, 50, 100 patients, 20 tirages). Vérifie que les
décisions au seuil servi sont inchangées.

Critère : sur les deux bases, ECE après <= 0,05 et borne haute de l'écart après − avant < 0.
Refuse de réécrire `results/recalibration_site.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.decision import expected_calibration_error  # noqa: E402
from src.eval.provenance import input_fingerprints, run_info  # noqa: E402

PLAN = "docs/plans/recalibration_site.md"
PROPOSED = date(2026, 12, 1)
BASES = {"deepdrid": Path("results/confirmation_deepdrid.npz"), "messidor2": Path("results/confirmation_messidor2.npz")}
THRESHOLDS = Path("results/decision_dr_screening.json")
RESULT = Path("results/recalibration_site.json")
CALIBRATION_SHARE, SPLIT_SEED = 0.30, 0
ECE_BINS, SEED, N_BOOT = 15, 42, 1000
SIZES, DRAWS = (25, 50, 100), 20
MAX_ECE = 0.05


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


class Platt:
    """Recalage à deux paramètres : sigmoïde(a · logit(p) + b)."""

    def __init__(self, y: np.ndarray, p: np.ndarray):
        model = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
        self.a, self.b = float(model.coef_[0, 0]), float(model.intercept_[0])

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.a * logit(p) + self.b)))


def split(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(groups))
    splitter = GroupShuffleSplit(1, test_size=1 - CALIBRATION_SHARE, random_state=SPLIT_SEED)
    return next(splitter.split(idx, groups=groups))


def paired_ece_diff(y: np.ndarray, before: np.ndarray, after: np.ndarray, groups: np.ndarray) -> dict:
    """ECE après − avant, mêmes tirages de patients pour les deux."""
    rng = np.random.default_rng(SEED)
    ids = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in ids}
    draws = []
    for _ in range(N_BOOT):
        i = np.concatenate([rows[g] for g in rng.choice(ids, len(ids), replace=True)])
        draws.append(
            expected_calibration_error(y[i], after[i], ECE_BINS) - expected_calibration_error(y[i], before[i], ECE_BINS)
        )
    point = expected_calibration_error(y, after, ECE_BINS) - expected_calibration_error(y, before, ECE_BINS)
    return {"diff": float(point), "ci": np.percentile(draws, [2.5, 97.5]).tolist()}


def size_curve(y, p, groups, calib: np.ndarray, evaluation: np.ndarray) -> dict:
    """ECE sur la partie évaluation après un recalage sur n patients de la partie recalage."""
    ids = np.unique(groups[calib])
    out = {}
    for n in SIZES:
        values = []
        for seed in range(DRAWS):
            pick = np.random.default_rng(seed).choice(ids, min(n, len(ids)), replace=False)
            rows = calib[np.isin(groups[calib], pick)]
            if len(np.unique(y[rows])) < 2:
                continue
            values.append(expected_calibration_error(y[evaluation], Platt(y[rows], p[rows])(p[evaluation]), ECE_BINS))
        out[str(n)] = {"draws": len(values), "median": float(np.median(values)), "range": [min(values), max(values)]}
    return out


def evaluate_base(y: np.ndarray, p: np.ndarray, groups: np.ndarray, threshold: float) -> dict:
    calib, evaluation = split(groups)
    platt = Platt(y[calib], p[calib])
    before, after = p[evaluation], platt(p[evaluation])
    same = bool(np.array_equal(before >= threshold, after >= platt(np.array([threshold]))[0]))
    if not same:
        raise RuntimeError("le recalage change des décisions : il devrait être monotone")
    ye, ge = y[evaluation], groups[evaluation]
    return {
        "patients": {"calibration": len(np.unique(groups[calib])), "evaluation": len(np.unique(ge))},
        "images": {"calibration": len(calib), "evaluation": len(evaluation)},
        "platt": {"a": platt.a, "b": platt.b},
        "ece_before": expected_calibration_error(ye, before, ECE_BINS),
        "ece_after": expected_calibration_error(ye, after, ECE_BINS),
        "ece_after_minus_before": paired_ece_diff(ye, before, after, ge),
        "decisions_unchanged": same,
        "calibration_size": size_curve(y, p, groups, calib, evaluation),
    }


def criterion_met(base: dict) -> bool:
    return bool(base["ece_after"] <= MAX_ECE and base["ece_after_minus_before"]["ci"][1] < 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan-valide", required=True, help="date de validation du plan par le tuteur (AAAA-MM-JJ)")
    args = parser.parse_args()
    validated = date.fromisoformat(args.plan_valide)
    if validated < PROPOSED:
        raise SystemExit("date de validation antérieure à la proposition du plan")
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")
    decision = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    threshold = decision["classes"]["DR"]["threshold_sensitivity"]["threshold"]
    report = {
        "plan": f"{PLAN}, validé par le tuteur le {validated.isoformat()}",
        "threshold_served": threshold,
        "run": run_info(),
        "inputs": input_fingerprints({**BASES, "thresholds": THRESHOLDS}),
        "bases": {},
    }
    for name, path in BASES.items():
        with np.load(path) as d:
            y = (d["grade"] >= 1).astype(int)
            report["bases"][name] = evaluate_base(y, d["p_dr_screening"].astype(np.float64), d["groups"], threshold)
        report["bases"][name]["criterion_met"] = criterion_met(report["bases"][name])
    report["criterion"] = f"sur les deux bases : ECE après <= {MAX_ECE} et borne haute de l'écart après − avant < 0"
    report["criterion_met"] = all(b["criterion_met"] for b in report["bases"].values())
    RESULT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("run", "inputs")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
