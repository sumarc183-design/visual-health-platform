#!/usr/bin/env python3
"""Construit `heads/lesions_green_cells.pt`, la seconde planche de `predict.py --explain` :
exactement la variante mesurée par `scripts/cartes_explain.py` (même `fit_cells`, mêmes 54
images d'apprentissage d'IDRiD, même cible), validée le 4 décembre 2026.

    python scripts/build_lesion_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cartes_explain import idrid_base  # noqa: E402
from scripts.localisation_externe import fit_cells, predict_cells  # noqa: E402
from scripts.localization_analysis import SIZE, lesion_target  # noqa: E402
from src.data.fundus_preprocess import common_mask  # noqa: E402
from src.explainability.lesion_cells import LESION_MODEL_V1, LesionCells, save_lesion_model  # noqa: E402
from src.explainability.localization import MODELS  # noqa: E402


def main() -> None:
    if LESION_MODEL_V1.exists():
        raise SystemExit(f"{LESION_MODEL_V1} existe déjà")
    fit, idrid = idrid_base(Path("data/raw/idrid_segmentation"))
    model = fit_cells(fit["tokens"], [lesion_target(m, "lesions") for m in fit["masks"]], common_mask(SIZE))
    scaler, clf, grid = model
    provenance = {
        "checkpoint_sha256": idrid["manifest"]["checkpoint_sha256"],
        "train": "IDRiD, 54 images d'apprentissage (segmentation), licence CC BY 4.0",
        "target": "union des lésions MA, HE, EX, SE",
        "plan": "docs/plans/cartes_explain.md (validé le 2026-12-04)",
        "sklearn": sklearn.__version__,
    }
    save_lesion_model(LESION_MODEL_V1, scaler, clf, grid, MODELS["RETFound-Green"]["image_size"], provenance)
    # La planche servie redonne la variante mesurée, case par case.
    served = LesionCells(LESION_MODEL_V1)
    measured = predict_cells(model, idrid["tokens"])
    step = measured.shape[1] // grid
    for tokens, expected in zip(idrid["tokens"], measured, strict=True):
        assert np.allclose(np.kron(served.probabilities(tokens), np.ones((step, step))), expected, atol=1e-6)
    print(f"{LESION_MODEL_V1} écrit ({grid}×{grid}, {len(served.coef)} dimensions), identique à la variante mesurée")


if __name__ == "__main__":
    main()
