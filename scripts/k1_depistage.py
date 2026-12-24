#!/usr/bin/env python3
"""Plan `docs/plans/k1_depistage.md` : K1 comme dépistage, seuil fixé d'avance, sur MMRDR et Jichi.

Seuil de K1 : sensibilité 0,90 sur la validation EyePACS (998 images), même méthode que le seuil servi
de V. Aux seuils fixés, sans réglage sur les bases : sensibilité, spécificité, fausses alertes et cas
ratés pour 100, MMRDR par image, moitié « test » de Jichi par patient (moyenne par œil, puis maximum).
IC à 95 % par bootstrap apparié (1 000 tirages, graine 42).

Critères sur chaque base : borne basse de la sensibilité de K1 ≥ 0,80 ; fausses alertes K1 − V,
borne haute < 0. Les scores de K1 sont ceux déjà calculés (Jichi le 20 décembre, MMRDR le 23),
vérifiés par leurs clés et l'empreinte de K1. Calcul sur ce PC ; totaux seulement.

    python scripts/k1_depistage.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.brset import patients_of  # noqa: E402
from scripts.confirmation_external import (  # noqa: E402
    CHECKPOINTS,
    SCREENING_HEAD,
    SCREENING_THRESHOLDS,
    SIZES,
    embeddings,
    load_served_head,
)
from scripts.green_analysis import external_labels  # noqa: E402
from scripts.green_etape1 import K1_FINGERPRINT, K1_JICHI  # noqa: E402
from scripts.green_etape2 import read_table  # noqa: E402
from scripts.modele_classique import check_split, eyepacs_split  # noqa: E402
from scripts.valeur_ajoutee import JICHI_GREEN, jichi_split  # noqa: E402
from src.eval.decision import choose_threshold  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/k1_depistage.md"
RESULT = Path("results/k1_depistage.json")
K1_VALIDATION = Path("embeddings/k1_k3/k1_eyepacs_validation.npz")
K1_MMRDR = Path("embeddings/green_adapte/k1_mmrdr.npz")  # scores du 23 décembre (étape 2 de G)
SEED, N_BOOT = 42, 1000
TARGET, USE_SENSITIVITY = 0.90, 0.80


def k1_threshold(embeddings_dir: Path = Path("embeddings")) -> float:
    """Sensibilité 0,90 sur la validation EyePACS de K1, coupe de la tête servie vérifiée."""
    eye = external_labels(embeddings_dir, "eyepacs")
    y = (eye["diagnosis"].to_numpy() >= 1).astype(int)
    _, held = eyepacs_split(y.astype(np.float32), list(eye["group"]))
    check_split(held)
    with np.load(K1_VALIDATION) as validation:
        if list(validation["keys"]) != list(eye["key"].iloc[held]):
            raise ValueError("K1 et la tête servie n'ont pas la même coupe d'EyePACS")
        p = validation["p"].astype(np.float64)
    return float(choose_threshold(y[held], p, "sensitivity", TARGET))


def stored_scores(path: Path, keys: np.ndarray, fingerprint_field: str) -> np.ndarray:
    """Scores de K1 déjà calculés : mêmes images, même K1."""
    with np.load(path, allow_pickle=True) as f:  # fichiers écrits par nos scripts, hors dépôt
        if str(f[fingerprint_field]) != K1_FINGERPRINT:
            raise ValueError(f"{path} : scores d'un autre K1")
        if [str(k) for k in f["keys"]] != [str(k) for k in keys]:
            raise ValueError(f"{path} : images différentes")
        return f["p"].astype(np.float64)


def decisions(sick: np.ndarray, decided: np.ndarray) -> dict[str, float]:
    return {
        "sensitivity": float(np.mean(decided[sick])),
        "specificity": float(np.mean(~decided[~sick])),
        "false_alerts_per_100": 100 * float(np.mean(decided & ~sick)),
        "missed_per_100": 100 * float(np.mean(~decided & sick)),
    }


def measure(sick: np.ndarray, p: dict[str, np.ndarray], thresholds: dict[str, float]) -> dict[str, float]:
    out = {}
    for name in ("V", "K1"):
        for k, v in decisions(sick, p[name] >= thresholds[name]).items():
            out[f"{k}_{name}"] = v
    out["false_alerts_per_100_K1_minus_V"] = out["false_alerts_per_100_K1"] - out["false_alerts_per_100_V"]
    out["sensitivity_K1_minus_V"] = out["sensitivity_K1"] - out["sensitivity_V"]
    return out


def paired_bootstrap(sick: np.ndarray, p: dict[str, np.ndarray], thresholds: dict[str, float]) -> dict:
    """Mêmes tirages d'unités (images ou patients) pour les deux modèles ; seuils fixes."""
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(sick), len(sick))
        draws.append(measure(sick[i], {k: v[i] for k, v in p.items()}, thresholds))
    frame = pd.DataFrame(draws)
    return {c: np.percentile(frame[c], [2.5, 97.5]).tolist() for c in frame}


def base_result(sick: np.ndarray, p: dict[str, np.ndarray], thresholds: dict[str, float], unit: str) -> dict:
    point = measure(sick, p, thresholds)
    ci = paired_bootstrap(sick, p, thresholds)
    return {
        "unit": unit,
        "n": int(len(sick)),
        "with_dr": int(sick.sum()),
        "point": point,
        "ci95_paired_bootstrap": ci,
        "use_condition_met": ci["sensitivity_K1"][0] >= USE_SENSITIVITY,
        "false_alerts_reduced": ci["false_alerts_per_100_K1_minus_V"][1] < 0,
    }


def verdict(bases: dict[str, dict]) -> dict:
    use = all(b["use_condition_met"] for b in bases.values())
    fewer = all(b["false_alerts_reduced"] for b in bases.values())
    if use and fewer:
        text = (
            "avec un seuil fixé d'avance, le modèle classique garde la sensibilité du dépistage servi "
            "et réduit les fausses alertes sur deux bases indépendantes"
        )
        consequence = "proposer K1 comme dépistage servi, après accord ; V reste le socle des autres usages"
    elif fewer:
        text = "K1 réduit les fausses alertes, mais son seuil doit être adapté au site"
        consequence = "K1 seulement avec un seuil adapté au site"
    else:
        text = "pas de réduction démontrée en service"
        consequence = "V reste servi"
    return {
        "use_condition_both": use,
        "false_alerts_reduced_both": fewer,
        "statement": text,
        "consequence": consequence,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mmrdr-root", type=Path, default=Path("data/raw/mmrdr"))
    parser.add_argument("--jichi-root", type=Path, default=Path("data/raw/jichi"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique")

    # Tout ce qui ne mesure rien est préparé et contrôlé avant la réservation.
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    thresholds = {
        "V": float(served.thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"]),
        "K1": k1_threshold(args.embeddings),
    }
    mmrdr, _ = read_table(args.mmrdr_root)
    X_m = embeddings(mmrdr, "green", args.embeddings / f"mmrdr_crop-mask_{SIZES['green']}_green.npz")
    p_mmrdr = {
        "V": served.probabilities(X_m)[:, 0].astype(np.float64),
        "K1": stored_scores(K1_MMRDR, mmrdr["key"].to_numpy(), "fingerprint"),
    }
    table, _, test = jichi_split(args.jichi_root)
    part = table[test].reset_index(drop=True)
    X_j = embeddings(table, "green", JICHI_GREEN)
    v_images = served.probabilities(X_j[test])[:, 0].astype(np.float64)
    k1_images = stored_scores(K1_JICHI, part["key"].to_numpy(), "k1")
    v_patients, k1_patients = patients_of(part, v_images), patients_of(part, k1_images)
    if not v_patients.drop(columns=v_patients.filter(like="score").columns).equals(
        k1_patients.drop(columns=k1_patients.filter(like="score").columns)
    ):
        raise ValueError("Jichi : patients différents pour V et K1")
    p_jichi = {"V": v_patients["score_mean"].to_numpy(), "K1": k1_patients["score_mean"].to_numpy()}

    with single_run(RESULT) as save:
        bases = {
            "mmrdr": base_result(mmrdr["y"].to_numpy().astype(bool), p_mmrdr, thresholds, "image"),
            "jichi_test": base_result(v_patients["grade"].to_numpy() >= 1, p_jichi, thresholds, "patient"),
        }
        report = {
            "plan": PLAN,
            "status": "externe exposé : bases déjà lues pour K1, seuils fixés d'avance sur EyePACS",
            "run": run_info(),
            "k1_fingerprint": K1_FINGERPRINT,
            "served_head": served.identity,
            "thresholds_fixed_on_eyepacs_validation": thresholds,
            "bases": bases,
            "verdict": verdict(bases),
        }
        save(report)
    for name, b in bases.items():
        pt = b["point"]
        print(
            f"{name} : K1 sensibilité {pt['sensitivity_K1']:.3f}, fausses alertes {pt['false_alerts_per_100_K1']:.1f}",
            f"| V sensibilité {pt['sensitivity_V']:.3f}, fausses alertes {pt['false_alerts_per_100_V']:.1f}",
        )
    print(json.dumps(report["verdict"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
