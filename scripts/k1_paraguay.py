#!/usr/bin/env python3
"""Plan `docs/plans/k1_paraguay.md` : V et K1 sur la base du Paraguay (Zenodo 4891308), jamais lue.

Catégories lues dans `Annotations of the classifications.xlsx` (colonne `Status`), vérifiées contre le
dossier de chaque image ; correspondance fixée par le plan (sévère et très sévère = 3, proliférante
et avancée = 4). Pas d'identifiant patient : par image. Doublons exacts des bases déjà utilisées
retirés. Toute rétinopathie, seuils A : critères du plan K1. À adresser, seuils B : lecture du plan
« à adresser ». Bootstrap apparié (1 000 tirages, graine 42). Calcul sur ce PC ; totaux seulement.

    python scripts/k1_paraguay.py --structure     # effectifs, aucun score
    python scripts/k1_paraguay.py                 # passage unique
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
from scripts.k1_a_adresser import evaluate, eyepacs_validation, fixed_thresholds  # noqa: E402
from scripts.k1_depistage import base_result, verdict  # noqa: E402
from scripts.valeur_ajoutee import load_k1  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/k1_paraguay.md"
RESULT = Path("results/k1_paraguay.json")
ANNOTATIONS = "Annotations of the classifications.xlsx"
STAGES = {
    "No DR signs": 0,
    "Mild (or early) NPDR": 1,
    "Moderate NPDR": 2,
    "Severe NPDR": 3,
    "Very Severe NPDR": 3,
    "PDR": 4,
    "Advanced PDR": 4,
}


def read_table(root: Path) -> pd.DataFrame:
    """Une ligne par image : clé, chemin, catégorie, stade ; la catégorie doit être celle du dossier."""
    raw = pd.read_excel(root / ANNOTATIONS)
    if list(raw.columns) != ["Image", "Format", "Status"]:
        raise ValueError(f"annotations : colonnes {list(raw.columns)}")
    status = raw["Status"].astype(str).str.strip()
    unknown = sorted(set(status) - set(STAGES))
    if unknown:
        raise ValueError(f"catégories inconnues : {unknown}")
    files = {p.stem: p for p in (root / "images").glob("*/*.jpg")}
    keys = raw["Image"].astype(int).astype(str)
    missing = [k for k in keys if k not in files]
    if missing or len(files) != len(raw) or keys.duplicated().any():
        raise ValueError("images et annotations ne correspondent pas une à une")
    folder = [files[k].parent.name.split(". ", 1)[-1] for k in keys]
    if folder != status.tolist():
        raise ValueError("une catégorie des annotations diffère du dossier de l'image")
    table = pd.DataFrame({"key": [f"{k}.jpg" for k in keys], "path": [str(files[k]) for k in keys]})
    table["category"] = status.to_numpy()
    table["grade"] = status.map(STAGES).astype(int).to_numpy()
    return table


def structure(table: pd.DataFrame) -> dict:
    return {
        "images": len(table),
        "by_category": {c: int((table["category"] == c).sum()) for c in STAGES},
        "by_grade": {str(g): int((table["grade"] == g).sum()) for g in range(5)},
        "any_dr": int((table["grade"] >= 1).sum()),
        "referable": int((table["grade"] >= 2).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--structure", action="store_true", help="effectifs seulement, aucun score")
    parser.add_argument("--root", type=Path, default=Path("data/raw/paraguay_dr"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()
    table = read_table(args.root)
    if args.structure:
        print(json.dumps(structure(table), indent=1))
        return
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique")

    # Tout ce qui ne mesure rien est préparé et contrôlé avant la réservation.
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    served_v = float(served.thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"])
    thresholds = fixed_thresholds(*eyepacs_validation(served, args.embeddings), served_v)
    if file_fingerprint(K1_DIR / "k1_convnext_tiny.pt") != K1_FINGERPRINT:
        raise ValueError("K1 n'est pas le modèle des plans K1")
    k1 = load_k1(K1_DIR)
    removed = exact_duplicates(table["path"].tolist(), args.root.parent)
    kept = table.drop(index=removed).reset_index(drop=True)
    X = embeddings(kept, "green", args.embeddings / f"paraguay_crop-mask_{SIZES['green']}_green.npz")
    p = {
        "V": served.probabilities(X)[:, 0].astype(np.float64),
        "K1": cached_scores("paraguay", "k1", K1_FINGERPRINT, k1, kept["key"].to_numpy(str), kept["path"]),
    }

    with single_run(RESULT) as save:
        grade = kept["grade"].to_numpy()
        any_dr = base_result(grade >= 1, p, thresholds["A_any_dr"], "image")
        referable = evaluate(grade, p, thresholds)
        report = {
            "plan": PLAN,
            "status": "externe indépendant : base jamais lue, seuils fixés d'avance sur EyePACS",
            "dataset": "Paraguay, Zenodo 4891308 (Hôpital de Clínicas, Asunción), unité : image",
            "run": run_info(),
            "labels_fingerprint": file_fingerprint(args.root / ANNOTATIONS),
            "k1_fingerprint": K1_FINGERPRINT,
            "served_head": served.identity,
            "thresholds_fixed_on_eyepacs_validation": thresholds,
            "structure": structure(table),
            "removed_exact_duplicates_of_used_bases": len(removed),
            "any_dr": any_dr,
            "any_dr_verdict": verdict({"paraguay": any_dr}),
            "referable": referable,
        }
        save(report)
    pt = any_dr["point"]
    print(
        f"toute rétinopathie : K1 sensibilité {pt['sensitivity_K1']:.3f}, fausses alertes",
        f"{pt['false_alerts_per_100_K1']:.1f} | V {pt['sensitivity_V']:.3f}, {pt['false_alerts_per_100_V']:.1f}",
    )
    for model in ("V", "K1"):
        b = referable["B_referable"][model]
        print(
            f"à adresser, seuil B, {model} : sensibilité {b['point']['sensitivity_referable']:.3f},",
            f"spécificité {b['point']['specificity_not_referable']:.3f}, au niveau : {b['at_published_level']}",
        )
    print(json.dumps(report["any_dr_verdict"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
