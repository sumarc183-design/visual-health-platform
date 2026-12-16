#!/usr/bin/env python3
"""Doublons entre les bases de confirmation de la rétinopathie et l'apprentissage des têtes (CPU).

Contrôle ajouté le 16 décembre 2026, après lecture des confirmations : l'essai multi-sites a
montré que des images d'IDRiD sont aussi dans RFMiD. Pour Messidor-2, IDRiD, DeepDRiD et FDR26 :
- images presque identiques (cosinus Green >= 0,999) à une image d'apprentissage des têtes
  (entraînement RFMiD, EyePACS) ;
- mesures archivées recalculées sans ces images. Ni tête, ni seuil, ni score n'est recalculé.

Passage unique ; seuls des totaux sont écrits.

    python scripts/doublons_confirmations_retine.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.depistage_multi_sites import linked_rows  # noqa: E402
from scripts.green_analysis import cached, external_labels  # noqa: E402
from scripts.robustness_checks import load  # noqa: E402
from src.eval.decision import decision_metrics  # noqa: E402
from src.eval.metrics import _auroc, paired_bootstrap_diff, rate_ci  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402

RESULT = Path("results/doublons_confirmations_retine.json")
THRESHOLDS = Path("results/decision_dr_screening.json")
EMBEDDINGS, RFMID = Path("embeddings"), Path("data/raw/rfmid")
BASES = ("messidor2", "idrid", "deepdrid", "fdr26")


def measures(y, p_screen, p_retfound, p_green, groups, threshold: float) -> dict:
    decided, groups = p_screen >= threshold, list(groups)
    m = decision_metrics(y, p_screen, threshold)
    return {
        "images": len(y),
        "dr": int(y.sum()),
        "sensitivity": m["sensitivity"],
        "sensitivity_ci": rate_ci(y, decided, groups, True),
        "specificity": m["specificity"],
        "specificity_ci": rate_ci(y, decided, groups, False),
        "ppv": m["ppv"],
        "auroc_retfound": _auroc(y, p_retfound),
        "auroc_green": _auroc(y, p_green),
        "green_minus_retfound": paired_bootstrap_diff(
            y[:, None], p_retfound[:, None], p_green[:, None], ["DR"], groups, n_boot=1000
        )["DR"],
    }


def compare(z, linked: np.ndarray, threshold: float) -> dict:
    """Mesures sur toutes les images, puis sans les images liées à l'apprentissage."""
    y = (z["grade"] >= 1).astype(int)
    keep = np.setdiff1d(np.arange(len(y)), linked)
    columns = [z[k] for k in ("p_dr_screening", "p_retfound", "p_green", "groups")]
    out = {"linked_images": len(linked), "all_images": measures(y, *columns, threshold)}
    if len(linked):
        out["without_linked"] = measures(y[keep], *(c[keep] for c in columns), threshold)
    return out


def main() -> None:
    with single_run(RESULT) as save:
        thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
        threshold = thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"]
        train = np.vstack(
            [
                cached(EMBEDDINGS, "RETFound-Green", "rfmid", load("rfmid", RFMID, "train").image_keys),
                cached(EMBEDDINGS, "RETFound-Green", "eyepacs", list(external_labels(EMBEDDINGS, "eyepacs")["key"])),
            ]
        )
        bases = {}
        for name in BASES:
            with np.load(f"results/confirmation_{name}.npz", allow_pickle=False) as f:
                z = {k: f[k] for k in f.files}
            with np.load(EMBEDDINGS / f"{name}_crop-mask_392_green.npz", allow_pickle=False) as f:
                row = {k: i for i, k in enumerate(f["keys"].tolist())}
                X = f["X"][[row[k] for k in z["keys"].tolist()]].astype(np.float32)
            bases[name] = compare(z, linked_rows(X, train), threshold)
        save({"status": "contrôle ajouté après lecture", "run": run_info(), "threshold": threshold, "bases": bases})
    print(json.dumps(bases, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
