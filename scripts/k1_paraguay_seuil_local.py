#!/usr/bin/env python3
"""Plan `docs/plans/k1_paraguay_seuil_local.md` : seuils de V et K1 recalés sur place au Paraguay.

Moitiés « réglage » et « test » stratifiées par stade (graine 42), coupe par image. Seuil de chaque
modèle : sensibilité « toute rétinopathie » ≥ 0,90 sur « réglage », même méthode. Sur « test » :
sensibilité, spécificité, fausses alertes et cas ratés pour 100, bootstrap apparié (1 000 tirages,
graine 42). Critères : borne basse de la sensibilité de K1 ≥ 0,80 ; fausses alertes K1 − V, borne
haute < 0. Puis seuil choisi sur 50, 100 et 200 images de « réglage » (200 tirages). Scores de V et
K1 repris de l'évaluation du Paraguay (empreinte de K1 vérifiée). Totaux seulement.

    python scripts/k1_paraguay_seuil_local.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.confirmation_external import (  # noqa: E402
    CHECKPOINTS,
    SCREENING_HEAD,
    SCREENING_THRESHOLDS,
    SIZES,
    embeddings,
    load_served_head,
)
from scripts.green_etape2 import exact_duplicates  # noqa: E402
from scripts.k1_depistage import base_result, stored_scores, verdict  # noqa: E402
from scripts.k1_paraguay import read_table  # noqa: E402
from src.eval.decision import choose_threshold  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/k1_paraguay_seuil_local.md"
RESULT = Path("results/k1_paraguay_seuil_local.json")
K1_PARAGUAY = Path("embeddings/green_adapte/k1_paraguay.npz")  # scores du passage du 24 décembre
SEED, TARGET = 42, 0.90
SAMPLE_SIZES, DRAWS, SENSITIVITY_FLOOR = (50, 100, 200), 200, 0.85


def halves(grade: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    index = np.arange(len(grade))
    tune, _ = train_test_split(index, test_size=0.5, stratify=grade, random_state=seed)
    is_tune = np.isin(index, tune)
    return is_tune, ~is_tune


def local_thresholds(sick: np.ndarray, p: dict[str, np.ndarray], tune: np.ndarray) -> dict[str, float]:
    return {k: float(choose_threshold(sick[tune].astype(int), v[tune], "sensitivity", TARGET)) for k, v in p.items()}


def sample_size_curve(sick: np.ndarray, p: dict[str, np.ndarray], tune: np.ndarray, test: np.ndarray) -> dict:
    """Seuil choisi sur n images tirées de « réglage » (au moins un cas et un témoin), mesuré sur « test »."""
    rng = np.random.default_rng(SEED)
    pool = np.flatnonzero(tune)
    out = {}
    for n in SAMPLE_SIZES:
        rows = {k: {"sensitivity": [], "false_alerts_per_100": []} for k in p}
        done = 0
        while done < DRAWS:
            chosen = rng.choice(pool, size=n, replace=False)
            if sick[chosen].all() or not sick[chosen].any():
                continue
            done += 1
            for k, v in p.items():
                t = choose_threshold(sick[chosen].astype(int), v[chosen], "sensitivity", TARGET)
                decided = v[test] >= t
                rows[k]["sensitivity"].append(float(decided[sick[test]].mean()))
                rows[k]["false_alerts_per_100"].append(100 * float(np.mean(decided & ~sick[test])))
        out[str(n)] = {
            k: {
                "median_sensitivity": float(np.median(r["sensitivity"])),
                "median_false_alerts_per_100": float(np.median(r["false_alerts_per_100"])),
                "share_sensitivity_at_least_0_85": float(np.mean(np.array(r["sensitivity"]) >= SENSITIVITY_FLOOR)),
            }
            for k, r in rows.items()
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/raw/paraguay_dr"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique")

    # Tout ce qui ne mesure rien est préparé et contrôlé avant la réservation.
    table = read_table(args.root)
    removed = exact_duplicates(table["path"].tolist(), args.root.parent)
    kept = table.drop(index=removed).reset_index(drop=True)
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    X = embeddings(kept, "green", args.embeddings / f"paraguay_crop-mask_{SIZES['green']}_green.npz")
    p = {
        "V": served.probabilities(X)[:, 0].astype(np.float64),
        "K1": stored_scores(K1_PARAGUAY, kept["key"].to_numpy(), "fingerprint"),
    }
    grade = kept["grade"].to_numpy()
    sick = grade >= 1
    tune, test = halves(grade)

    with single_run(RESULT) as save:
        thresholds = local_thresholds(sick, p, tune)
        result = base_result(sick[test], {k: v[test] for k, v in p.items()}, thresholds, "image")
        report = {
            "plan": PLAN,
            "status": "adaptation locale : base déjà lue, seuils recalés sur la moitié « réglage »",
            "run": run_info(),
            "served_head": served.identity,
            "halves": {"tune": int(tune.sum()), "test": int(test.sum()), "test_with_dr": int(sick[test].sum())},
            "local_thresholds": thresholds,
            "test": result,
            "verdict": verdict({"paraguay_test": result}),
            "sample_size_curve": sample_size_curve(sick, p, tune, test),
        }
        save(report)
    pt = result["point"]
    print(
        f"seuils recalés {thresholds} | K1 sensibilité {pt['sensitivity_K1']:.3f}, fausses alertes",
        f"{pt['false_alerts_per_100_K1']:.1f} | V {pt['sensitivity_V']:.3f}, {pt['false_alerts_per_100_V']:.1f}",
    )
    print(json.dumps(report["verdict"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
