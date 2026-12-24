#!/usr/bin/env python3
"""Plan `docs/plans/k1_a_adresser.md` : K1 et V sur le critère des produits autorisés (repère exploratoire).

À adresser = stade ≥ 2. Seuils A (« toute rétinopathie », déjà fixés sur la validation EyePACS) et
B (« à adresser », sensibilité 0,90 sur la même validation, fixés ici, même méthode). MMRDR et
SUSTech-SYSU par image (stade 5 de SUSTech-SYSU exclu), moitié « test » de Jichi par patient (règle A
du 18 décembre : une image au-dessus du seuil suffit). IC à 95 % par bootstrap apparié (1 000
tirages, graine 42). Lecture : « au niveau des repères publiés » si bornes basses de la sensibilité
≥ 0,87 et de la spécificité (stades 0 et 1) ≥ 0,85. Calcul sur ce PC ; totaux seulement.

    python scripts/k1_a_adresser.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
from scripts.green_etape2 import read_table as mmrdr_table  # noqa: E402
from scripts.k1_depistage import K1_MMRDR, K1_VALIDATION, stored_scores  # noqa: E402
from scripts.k1_sustech import read_table as sustech_table  # noqa: E402
from scripts.modele_classique import check_split, eyepacs_split  # noqa: E402
from scripts.valeur_ajoutee import JICHI_GREEN, jichi_split  # noqa: E402
from src.eval.decision import choose_threshold  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.embedding_cache import file_fingerprint, load_checked  # noqa: E402

PLAN = "docs/plans/k1_a_adresser.md"
RESULT = Path("results/k1_a_adresser.json")
K1_SUSTECH = Path("embeddings/green_adapte/k1_sustech.npz")
EYEPACS_GREEN = "eyepacs_crop-mask_392_retfoundgreen_statedict.npz"
SEED, N_BOOT = 42, 1000
TARGET, REFERABLE = 0.90, 2
PUBLISHED = {"sensitivity": 0.87, "specificity": 0.85}  # plus basses valeurs publiées (IDx-DR, EyeArt)


def eyepacs_validation(served, embeddings_dir: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Stades et scores de V et K1 sur la validation EyePACS de la tête servie (998 images)."""
    eye = external_labels(embeddings_dir, "eyepacs")
    grade = eye["diagnosis"].to_numpy()
    _, held = eyepacs_split((grade >= 1).astype(np.float32), list(eye["group"]))
    check_split(held)
    keys = list(eye["key"].iloc[held])
    contract = {
        "checkpoint_sha256": file_fingerprint(CHECKPOINTS["green"]),
        "image_size": 392,
        "preprocess": "crop-mask",
    }
    X, _ = load_checked(embeddings_dir / EYEPACS_GREEN, keys, contract)
    with np.load(K1_VALIDATION) as validation:
        if list(validation["keys"]) != keys:
            raise ValueError("K1 et la tête servie n'ont pas la même coupe d'EyePACS")
        p_k1 = validation["p"].astype(np.float64)
    return grade[held], {"V": served.probabilities(X)[:, 0].astype(np.float64), "K1": p_k1}


def fixed_thresholds(grade: np.ndarray, p: dict[str, np.ndarray], served_v: float) -> dict[str, dict[str, float]]:
    """A : « toute rétinopathie » (V doit redonner son seuil servi) ; B : « à adresser »."""
    a = {k: float(choose_threshold((grade >= 1).astype(int), v, "sensitivity", TARGET)) for k, v in p.items()}
    if abs(a["V"] - served_v) > 1e-6:
        raise ValueError(f"V ne redonne pas son seuil servi ({a['V']} au lieu de {served_v})")
    b = {k: float(choose_threshold((grade >= REFERABLE).astype(int), v, "sensitivity", TARGET)) for k, v in p.items()}
    return {"A_any_dr": a, "B_referable": b}


def measure(grade: np.ndarray, decided: np.ndarray) -> dict[str, float]:
    referable = grade >= REFERABLE
    return {
        "sensitivity_referable": float(decided[referable].mean()),
        "specificity_not_referable": float((~decided[~referable]).mean()),
        "specificity_without_dr": float((~decided[grade == 0]).mean()),
        "referred_per_100": 100 * float(decided.mean()),
    }


def denominators(grade: np.ndarray) -> dict[str, int]:
    return {
        "all": len(grade),
        "referable": int((grade >= REFERABLE).sum()),
        "not_referable": int((grade < REFERABLE).sum()),
        "without_dr": int((grade == 0).sum()),
    }


def evaluate(grade: np.ndarray, p: dict[str, np.ndarray], thresholds: dict[str, dict[str, float]]) -> dict:
    """Chaque modèle à chaque seuil ; mêmes tirages pour tous (écarts appariés)."""
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(grade), len(grade)) for _ in range(N_BOOT)]
    out: dict = {"denominators": denominators(grade)}
    for rule, per_model in thresholds.items():
        out[rule] = {}
        for model, t in per_model.items():
            decided = p[model] >= t
            boot = pd.DataFrame([measure(grade[i], decided[i]) for i in draws])
            ci = {c: np.percentile(boot[c], [2.5, 97.5]).tolist() for c in boot}
            out[rule][model] = {
                "point": measure(grade, decided),
                "ci95": ci,
                "at_published_level": ci["sensitivity_referable"][0] >= PUBLISHED["sensitivity"]
                and ci["specificity_not_referable"][0] >= PUBLISHED["specificity"],
            }
    return out


def jichi_patients(part: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """Règle A du 18 décembre : score du patient = maximum de ses images ; stade = stade maximal."""
    return (
        pd.DataFrame({"group": part["group"].to_numpy(), "p": p, "grade": part["grade"].to_numpy()})
        .groupby("group")
        .agg(p=("p", "max"), grade=("grade", "max"))
        .reset_index()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mmrdr-root", type=Path, default=Path("data/raw/mmrdr"))
    parser.add_argument("--jichi-root", type=Path, default=Path("data/raw/jichi"))
    parser.add_argument("--sustech-root", type=Path, default=Path("data/raw/sustech_sysu"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique")

    # Tout ce qui ne mesure rien est préparé et contrôlé avant la réservation.
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    served_v = float(served.thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"])
    thresholds = fixed_thresholds(*eyepacs_validation(served, args.embeddings), served_v)
    bases: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}

    mmrdr, _ = mmrdr_table(args.mmrdr_root)
    X = embeddings(mmrdr, "green", args.embeddings / f"mmrdr_crop-mask_{SIZES['green']}_green.npz")
    bases["mmrdr"] = (
        mmrdr["grade"].to_numpy(),
        {
            "V": served.probabilities(X)[:, 0].astype(np.float64),
            "K1": stored_scores(K1_MMRDR, mmrdr["key"].to_numpy(), "fingerprint"),
        },
    )
    table, _, test = jichi_split(args.jichi_root)
    part = table[test].reset_index(drop=True)
    X = embeddings(table, "green", JICHI_GREEN)
    v = jichi_patients(part, served.probabilities(X[test])[:, 0].astype(np.float64))
    k1 = jichi_patients(part, stored_scores(K1_JICHI, part["key"].to_numpy(), "k1"))
    if not v[["group", "grade"]].equals(k1[["group", "grade"]]):
        raise ValueError("Jichi : patients différents pour V et K1")
    bases["jichi_test"] = (v["grade"].to_numpy(), {"V": v["p"].to_numpy(), "K1": k1["p"].to_numpy()})
    sustech, _ = sustech_table(args.sustech_root)
    X = embeddings(sustech, "green", args.embeddings / f"sustech_crop-mask_{SIZES['green']}_green.npz")
    scores = {
        "V": served.probabilities(X)[:, 0].astype(np.float64),
        "K1": stored_scores(K1_SUSTECH, sustech["key"].to_numpy(), "fingerprint"),
    }
    treated = sustech["grade"].to_numpy() == 5
    bases["sustech"] = (sustech["grade"].to_numpy()[~treated], {k: s[~treated] for k, s in scores.items()})

    with single_run(RESULT) as save:
        measured = {name: evaluate(grade, p, thresholds) for name, (grade, p) in bases.items()}
        report = {
            "plan": PLAN,
            "status": "repère exploratoire : bases déjà lues pour K1, autres patients que les produits",
            "run": run_info(),
            "k1_fingerprint": K1_FINGERPRINT,
            "served_head": served.identity,
            "thresholds_fixed_on_eyepacs_validation": thresholds,
            "units": {"mmrdr": "image", "jichi_test": "patient (règle A)", "sustech": "image"},
            "sustech_excluded_grade_5": int(treated.sum()),
            "published_reference": PUBLISHED,
            "bases": measured,
        }
        save(report)
    for name, m in measured.items():
        for rule in ("A_any_dr", "B_referable"):
            for model in ("V", "K1"):
                pt, level = m[rule][model]["point"], m[rule][model]["at_published_level"]
                print(
                    f"{name} {rule} {model} : sensibilité {pt['sensitivity_referable']:.3f},",
                    f"spécificité {pt['specificity_not_referable']:.3f}, au niveau : {level}",
                )


if __name__ == "__main__":
    main()
