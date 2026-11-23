#!/usr/bin/env python3
"""Échantillon d'images DDR à relire à l'œil pour le détecteur de qualité (seconde lecture).

Tirage fixe (graine 42) parmi les scores du détecteur du 10 nov. sur DDR, au seuil 0,989 :
- `false_alert_grade4` : 30 rétinopathies proliférantes signalées à tort (44 % de fausses
  alertes à ce stade : maladie prise pour un défaut ?) ;
- `false_alert_grade0` : 15 fonds sans rétinopathie signalés à tort (fausse alerte « pure ») ;
- `missed_ungradable` : 30 images non gradables non signalées ;
- `true_alert` : 30 images non gradables signalées.

Seules les clés et la catégorie sont écrites (`results/quality_ddr_review_sample.csv`) :
le notebook Kaggle `notebooks/kaggle_quality_ddr_extras.ipynb` en extrait les rétines,
`scripts/quality_ddr_review.py` produit ensuite en local les cartes d'occlusion.

Exemple :
    python scripts/quality_ddr_review_sample.py --embeddings embeddings
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.quality_ddr_validation import DDR_CACHE, DETECTOR, WARNING_THRESHOLD, Detector, load_cache  # noqa: E402

SEED = 42
CATEGORIES = {  # nom : (non gradable ?, signalée ?, stade imposé, effectif)
    "false_alert_grade4": (0, True, 4, 30),
    "false_alert_grade0": (0, True, 0, 15),
    "missed_ungradable": (1, False, None, 30),
    "true_alert": (1, True, None, 30),
}


def draw(labels: pd.DataFrame, scores: np.ndarray, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    flagged = scores >= WARNING_THRESHOLD
    parts = []
    for name, (ungradable, is_flagged, level, n) in CATEGORIES.items():
        m = (labels["ungradable"].to_numpy() == ungradable) & (flagged == is_flagged)
        if level is not None:
            m &= labels["level"].to_numpy() == level
        idx = np.sort(rng.choice(np.flatnonzero(m), size=n, replace=False))
        parts.append(pd.DataFrame({"key": labels["key"].to_numpy()[idx], "category": name}))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--out", type=Path, default=Path("results/quality_ddr_review_sample.csv"))
    args = parser.parse_args()
    labels = pd.read_csv(args.embeddings / "quality_ddr_labels.csv")
    X, _ = load_cache(args.embeddings / "quality_ddr_dinov2_vitb14.npz", list(labels["key"]), DDR_CACHE)
    sample = draw(labels, Detector(DETECTOR)(X))
    sample.to_csv(args.out, index=False, lineterminator="\n")
    print(sample["category"].value_counts().to_dict(), "->", args.out)


if __name__ == "__main__":
    main()
