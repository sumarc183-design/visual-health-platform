#!/usr/bin/env python3
"""Plan `docs/plans/k1_depistage.md`, ajout daté du 24 décembre : V et K1 sur SUSTech-SYSU, jamais lue.

Seuils déjà fixés sur la validation EyePACS (V : seuil servi ; K1 : sensibilité 0,90, même méthode).
Toutes les photos qui ont un stade ; échelle internationale (ICDR, colonne de `drLabels.csv`) ;
« toute rétinopathie » = stade 1 à 5 (5 : cicatrices de laser). Pas d'identifiant patient : par image.
Images identiques octet pour octet à une image d'une base déjà utilisée retirées, nombre publié.

Critères : borne basse de la sensibilité de K1 ≥ 0,80 ; fausses alertes K1 − V, borne haute < 0.
IC à 95 % par bootstrap apparié sur les images (1 000 tirages, graine 42). Calcul sur ce PC ; totaux
seulement.

    python scripts/k1_sustech.py --structure     # colonnes et effectifs, aucun score
    python scripts/k1_sustech.py                 # passage unique
"""

from __future__ import annotations

import argparse
import json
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
from scripts.green_etape1 import K1_DIR, K1_FINGERPRINT, cached_scores  # noqa: E402
from scripts.green_etape2 import exact_duplicates  # noqa: E402
from scripts.k1_depistage import base_result, k1_threshold, verdict  # noqa: E402
from scripts.valeur_ajoutee import load_k1  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/k1_depistage.md, ajout daté du 24 décembre 2026 (SUSTech-SYSU)"
RESULT = Path("results/k1_sustech.json")
LABELS = Path("originalImages/drLabels.csv")
ICDR = "DR_grade(International_Clinical_DR_Severity_Scale)"
GRADES = (0, 1, 2, 3, 4, 5)


def read_table(root: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(root / LABELS)
    if ICDR not in raw.columns or "Fundus_images" not in raw.columns:
        raise ValueError(f"drLabels.csv : colonnes {list(raw.columns)}")
    grade = pd.to_numeric(raw[ICDR], errors="coerce")
    valid = grade.isin(GRADES)
    table = pd.DataFrame({"key": raw["Fundus_images"].astype(str).str.strip(), "grade": grade})[valid]
    table["path"] = [str(root / "originalImages" / k) for k in table["key"]]
    exists = table["path"].map(lambda p: Path(p).is_file())
    if table["key"].duplicated().any():
        raise ValueError("drLabels.csv : une image figure deux fois")
    table = table[exists].reset_index(drop=True)
    table["grade"] = table["grade"].astype(int)
    table["y"] = (table["grade"] >= 1).astype(int)
    return table, {"without_valid_grade": int((~valid).sum()), "file_missing": int((~exists).sum())}


def structure(table: pd.DataFrame, excluded: dict) -> dict:
    return {
        "images": len(table),
        "by_grade": {str(g): int((table["grade"] == g).sum()) for g in GRADES},
        "any_dr": int(table["y"].sum()),
        "excluded": excluded,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--structure", action="store_true", help="colonnes et effectifs seulement, aucun score")
    parser.add_argument("--root", type=Path, default=Path("data/raw/sustech_sysu"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()
    table, excluded = read_table(args.root)
    if args.structure:
        print(json.dumps(structure(table, excluded), indent=1))
        return
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique")

    # Tout ce qui ne mesure rien est préparé et contrôlé avant la réservation.
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    thresholds = {
        "V": float(served.thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"]),
        "K1": k1_threshold(args.embeddings),
    }
    if file_fingerprint(K1_DIR / "k1_convnext_tiny.pt") != K1_FINGERPRINT:
        raise ValueError("K1 n'est pas le modèle évalué sur Jichi et MMRDR")
    k1 = load_k1(K1_DIR)
    removed = exact_duplicates(table["path"].tolist(), args.root.parent)
    kept = table.drop(index=removed).reset_index(drop=True)
    keys = kept["key"].to_numpy(str)
    X = embeddings(kept, "green", args.embeddings / f"sustech_crop-mask_{SIZES['green']}_green.npz")
    p = {
        "V": served.probabilities(X)[:, 0].astype(np.float64),
        "K1": cached_scores("sustech", "k1", K1_FINGERPRINT, k1, keys, kept["path"]),
    }

    with single_run(RESULT) as save:
        result = base_result(kept["y"].to_numpy().astype(bool), p, thresholds, "image")
        report = {
            "plan": PLAN,
            "status": "externe indépendant : base jamais lue, seuils fixés d'avance sur EyePACS",
            "dataset": "SUSTech-SYSU (figshare 12570770), échelle ICDR, unité : image (pas d'identifiant patient)",
            "run": run_info(),
            "labels_fingerprint": file_fingerprint(args.root / LABELS),
            "k1_fingerprint": K1_FINGERPRINT,
            "served_head": served.identity,
            "thresholds_fixed_on_eyepacs_validation": thresholds,
            "structure": structure(table, excluded),
            "removed_exact_duplicates_of_used_bases": len(removed),
            "sustech": result,
            "verdict": verdict({"sustech": result}),
        }
        save(report)
    pt = result["point"]
    print(
        f"K1 sensibilité {pt['sensitivity_K1']:.3f}, fausses alertes {pt['false_alerts_per_100_K1']:.1f}",
        f"| V sensibilité {pt['sensitivity_V']:.3f}, fausses alertes {pt['false_alerts_per_100_V']:.1f}",
    )
    print(json.dumps(report["verdict"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
