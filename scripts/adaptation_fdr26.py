#!/usr/bin/env python3
"""Adapter le seuil du dépistage à un nouveau site : FDR26 (plan `docs/plans/adaptation_fdr26.md`).

Scores du passage unique du 7 décembre 2026 (`results/confirmation_fdr26.npz`), sans nouveau
calcul d'embedding. Découpage par patient 50/50, stratifié par stade maximal du patient,
graine 42. Seuil choisi sur la moitié « réglage » par la règle du seuil servi
(`choose_threshold`, politique « sensitivity », cible 0,90, par image), mesuré sur la moitié
« test » avec le seuil servi en comparaison. Critère : borne basse de la sensibilité au seuil
adapté >= 0,80. Descriptif : seuil choisi sur 50, 100, 200 et 400 patients (200 tirages).
Passage unique : refuse de réécrire le rapport.

    python scripts/adaptation_fdr26.py --plan-valide AAAA-MM-JJ
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.confirmation_external import CRITERION_SENSITIVITY, screening  # noqa: E402
from src.eval.decision import choose_threshold  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/adaptation_fdr26.md"
PROPOSED = date(2026, 12, 7)
SEED, TARGET = 42, 0.90
SNAPSHOT = Path("results/confirmation_fdr26.npz")
SERVED = Path("results/confirmation_fdr26.json")
RESULT = Path("results/adaptation_fdr26.json")
SIZES, DRAWS = (50, 100, 200, 400), 200


def split_patients(groups: np.ndarray, grade: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Masques « réglage » et « test » : moitiés de patients, stratifiées par stade maximal."""
    patients = np.unique(groups)
    worst = np.array([grade[groups == g].max() for g in patients])
    tune, _ = train_test_split(patients, test_size=0.5, stratify=worst, random_state=seed)
    is_tune = np.isin(groups, tune)
    return is_tune, ~is_tune


def sample_size_curve(y, p, groups, test, tune, seed: int = SEED) -> dict:
    """Sensibilité sur « test » au seuil choisi sur n patients tirés de « réglage »."""
    rng = np.random.default_rng(seed)
    patients = np.unique(groups[tune])
    out = {}
    for n in SIZES:
        if n > len(patients):
            out[str(n)] = {"skipped": f"moitié « réglage » de {len(patients)} patients seulement"}
            continue
        sens = []
        for _ in range(DRAWS):
            chosen = np.isin(groups, rng.choice(patients, size=n, replace=False))
            threshold = choose_threshold(y[chosen], p[chosen], "sensitivity", TARGET)
            sens.append(float((p[test][y[test] == 1] >= threshold).mean()) if np.isfinite(threshold) else np.nan)
        sens = np.array(sens)
        out[str(n)] = {
            "median_sensitivity": float(np.nanmedian(sens)),
            "share_at_least_0_80": float(np.mean(sens >= CRITERION_SENSITIVITY)),
            "draws_without_positive": int(np.isnan(sens).sum()),
        }
    return out


def analyse(y, grade, groups, p, served_threshold) -> dict:
    tune, test = split_patients(groups, grade)
    threshold = choose_threshold(y[tune], p[tune], "sensitivity", TARGET)
    g_test = list(groups[test])
    adapted = screening(y[test], p[test], threshold, g_test, grade[test])
    served = screening(y[test], p[test], served_threshold, g_test, grade[test])
    return {
        "tune": {"images": int(tune.sum()), "patients": int(len(np.unique(groups[tune])))},
        "test": {"images": int(test.sum()), "patients": int(len(np.unique(groups[test])))},
        "adapted_threshold": threshold,
        "served_threshold": served_threshold,
        "test_at_adapted_threshold": adapted,
        "test_at_served_threshold": served,
        "sample_size_curve": sample_size_curve(y, p, groups, test, tune),
        "criterion_met": bool(adapted["sensitivity_ci"][0] >= CRITERION_SENSITIVITY),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan-valide", required=True)
    args = parser.parse_args()
    if date.fromisoformat(args.plan_valide) < PROPOSED:
        raise SystemExit(f"--plan-valide doit être >= {PROPOSED}")
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")
    z = np.load(SNAPSHOT, allow_pickle=False)
    grade, groups, p = z["grade"], z["groups"].astype(str), z["p_dr_screening"]
    y = (grade >= 1).astype(np.float32)
    served_threshold = json.loads(SERVED.read_text(encoding="utf-8"))["dr_screening_threshold"]
    report = {
        "plan": f"{PLAN}, validé par le tuteur le {args.plan_valide}",
        "run": run_info(),
        "inputs": {"snapshot_sha256": file_fingerprint(SNAPSHOT), "served_report_sha256": file_fingerprint(SERVED)},
        **analyse(y, grade, groups, p, served_threshold),
    }
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    a, s = report["test_at_adapted_threshold"], report["test_at_served_threshold"]
    print(f"seuil adapté {report['adapted_threshold']:.4f} (servi {served_threshold:.4f})")
    print(
        f"test : sensibilité {a['sensitivity']:.3f} {a['sensitivity_ci']} (servi {s['sensitivity']:.3f}), "
        f"spécificité {a['specificity']:.3f} (servi {s['specificity']:.3f})"
    )
    print("courbe :", report["sample_size_curve"], "critère :", report["criterion_met"])


if __name__ == "__main__":
    main()
