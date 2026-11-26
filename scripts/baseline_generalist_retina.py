#!/usr/bin/env python3
"""Référence simple en rétine : un modèle généraliste (DINOv2-B) contre Green (CPU).

Plan : `docs/plans/references_simples.md` (empreinte 1e1c199), validé par le tuteur au
Point du 25 novembre 2026, avant tout calcul. Rien n'est réglé après lecture.

- DINOv2-B (ViT-B/14, images naturelles), embeddings `crop-mask` 224 px calculés par
  `scripts/extract_embeddings.py --backbone dinov2`, contre Green (392 px, résolution
  d'origine), avec la même tête linéaire (`head_scores`, réglages de la baseline, graine 42)
  apprise sur l'entraînement et lue une fois au test.
- RFMiD (principale) : découpage officiel, AUROC macro au test, écart Green - DINOv2-B avec
  IC à 95 % par bootstrap apparié sur les images (1 000 tirages, graine 42). Critère :
  borne basse > 0.
- ODIR-5K, étiquettes par œil (confirmation, sans critère) : découpage par patient
  70/15/15, bootstrap par patient. **Écart au plan, signalé** : le plan prévoyait Green sur
  ODIR, mais aucun embedding Green d'ODIR n'existe, et ODIR fait partie du
  pré-entraînement de Green. La confirmation compare donc DINOv2-B à RETFound (224 px),
  le modèle de la baseline ODIR. RETFound est aussi rapporté sur RFMiD, sans critère.

Sortie : `results/baseline_generalist_retina.json` (totaux seulement).

Exemple :
    python scripts/baseline_generalist_retina.py --rfmid-root data/raw/rfmid --odir-root data/raw/odir
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.green_analysis import cached  # noqa: E402
from scripts.robustness_checks import embeddings as retfound_embeddings  # noqa: E402
from scripts.robustness_checks import load  # noqa: E402
from src.data.fundus_preprocess import PREPROCESS_VERSION  # noqa: E402
from src.eval.metrics import evaluate_multilabel, paired_bootstrap_diff  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.classifier_head import head_scores  # noqa: E402
from src.models.embedding_cache import cache_file_name, file_fingerprint, load_checked  # noqa: E402

PLAN = "docs/plans/references_simples.md (empreinte 1e1c199, validé le 25 nov. 2026)"
SEED = 42
N_BOOT = 1000
DINOV2_SIZE = 224


def dinov2(directory: Path, checkpoint: Path, dataset: str, keys: list[str]) -> np.ndarray:
    expected = {
        "checkpoint_sha256": file_fingerprint(checkpoint),
        "preprocess": "crop-mask",
        "preprocess_version": PREPROCESS_VERSION,
        "image_size": DINOV2_SIZE,
    }
    path = directory / cache_file_name(dataset, "crop-mask", DINOV2_SIZE, checkpoint)
    X, _ = load_checked(path, keys, expected)
    return X.astype(np.float32)


def test_scores(X: dict[str, np.ndarray], y_train: np.ndarray) -> np.ndarray:
    """Tête de la baseline apprise sur l'entraînement, appliquée au test."""
    with contextlib.redirect_stdout(io.StringIO()):
        return head_scores(X["train"], y_train, X["test"], SEED)


def compare(name: str, root: Path, models: dict, pairs: list[tuple[str, str]]) -> dict:
    """Mêmes images et même tête pour chaque modèle ; écarts appariés « a - b » pour chaque paire."""
    sets = {s: load(name, root, s) for s in ("train", "test")}
    names = sets["train"].class_names
    y = {s: ds.df[names].to_numpy(np.float32) for s, ds in sets.items()}
    scores = {
        m: test_scores({s: get(name, ds.image_keys) for s, ds in sets.items()}, y["train"]) for m, get in models.items()
    }
    evals = {m: evaluate_multilabel(y["test"], p, names) for m, p in scores.items()}
    report = {
        "train_images": len(sets["train"]),
        "test_images": len(sets["test"]),
        "auroc_macro": {m: e["auroc_macro"] for m, e in evals.items()},
        "auroc_per_class": {m: e["auroc_per_class"] for m, e in evals.items()},
    }
    for a, b in pairs:
        diff = paired_bootstrap_diff(y["test"], scores[b], scores[a], names, sets["test"].groups, N_BOOT, SEED)
        report[f"{a}_minus_{b}"] = diff
        report["classes_in_test"] = len(diff) - 1
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rfmid-root", type=Path, required=True)
    parser.add_argument("--odir-root", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--dinov2-checkpoint", type=Path, default=Path("third_party/dinov2/dinov2_vitb14_timm.pth"))
    parser.add_argument("--out", type=Path, default=Path("results/baseline_generalist_retina.json"))
    args = parser.parse_args()

    def get_dinov2(dataset: str, keys: list[str]) -> np.ndarray:
        return dinov2(args.embeddings, args.dinov2_checkpoint, dataset, keys)

    def get_green(dataset: str, keys: list[str]) -> np.ndarray:
        return cached(args.embeddings, "RETFound-Green", dataset, keys)

    def get_retfound(dataset: str, keys: list[str]) -> np.ndarray:
        return retfound_embeddings(args.embeddings, dataset, "crop-mask", keys)

    rfmid = compare(
        "rfmid",
        args.rfmid_root,
        {"green": get_green, "dinov2": get_dinov2, "retfound": get_retfound},
        [("green", "dinov2"), ("retfound", "dinov2")],
    )
    odir = compare("odir", args.odir_root, {"retfound": get_retfound, "dinov2": get_dinov2}, [("retfound", "dinov2")])
    macro = rfmid["green_minus_dinov2"]["macro"]
    report = {
        "plan": PLAN,
        "run": run_info(),
        "bootstrap": {"rfmid": "image", "odir": "patient", "n_boot": N_BOOT, "seed": SEED, "paired": True},
        "rfmid": rfmid,
        "criterion": {
            "rule": "RFMiD test : borne basse de l'écart Green - DINOv2-B > 0",
            "diff": macro["diff"],
            "ci95": macro["ci"],
            "met": bool(macro["ci"][0] > 0),
        },
        "odir_eye_labels": odir,
        "deviation": "ODIR : RETFound au lieu de Green (pas d'embedding Green d'ODIR ; ODIR est dans le "
        "pré-entraînement de Green)",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("RFMiD test :", {m: round(v, 3) for m, v in rfmid["auroc_macro"].items()})
    print(
        f"Green - DINOv2-B {macro['diff']:+.3f} [{macro['ci'][0]:+.3f} ; {macro['ci'][1]:+.3f}]",
        "-> critère atteint" if report["criterion"]["met"] else "-> critère non atteint",
    )
    r = rfmid["retfound_minus_dinov2"]["macro"]
    print(f"RETFound - DINOv2-B (RFMiD) {r['diff']:+.3f} [{r['ci'][0]:+.3f} ; {r['ci'][1]:+.3f}]")
    o = odir["retfound_minus_dinov2"]["macro"]
    print("ODIR test :", {m: round(v, 3) for m, v in odir["auroc_macro"].items()})
    print(f"RETFound - DINOv2-B (ODIR) {o['diff']:+.3f} [{o['ci'][0]:+.3f} ; {o['ci'][1]:+.3f}]")


if __name__ == "__main__":
    main()
