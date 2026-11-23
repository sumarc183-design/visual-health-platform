#!/usr/bin/env python3
"""Vérifie que `predict.py --quality-warning` redonne les scores archivés du détecteur.

De l'image d'origine au score, `src/pipeline/quality_warning.py` doit retrouver les scores
de validation DeepDRiD enregistrés le 10 novembre (`results/quality_deepdrid_detector.npz`,
`val_scores`, dans l'ordre de `load_split(..., "val")`). Contrôle sur les N premières
images ; échec si un score s'écarte de plus de la tolérance ou si une décision au seuil
change.

    python scripts/check_quality_warning.py --deepdrid-root data/raw/deepdrid/regular_fundus_images \\
        --out results/quality_warning_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.deepdrid import load_split  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.pipeline.quality_warning import DETECTOR, THRESHOLD, QualityWarning  # noqa: E402

TOLERANCE = 1e-4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deepdrid-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("third_party/dinov2/dinov2_vitb14_timm.pth"))
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    warning = QualityWarning(args.checkpoint)
    val = load_split(args.deepdrid_root, "val")
    with np.load(DETECTOR) as z:
        archived = z["val_scores"].astype(np.float64)
    if len(archived) != len(val):
        raise ValueError(f"{len(val)} images de validation pour {len(archived)} scores archivés")
    n = min(args.n, len(val))
    local = np.array([warning(p).score for p in val["path"].iloc[:n]])
    gap = float(np.abs(local - archived[:n]).max())
    changed = int(((local >= THRESHOLD) != (archived[:n] >= THRESHOLD)).sum())
    report = {
        "run": run_info(),
        "images": n,
        "max_score_gap": gap,
        "tolerance": TOLERANCE,
        "decisions_changed": changed,
        "flagged": int((local >= THRESHOLD).sum()),
        "ok": gap <= TOLERANCE and changed == 0,
        **warning.provenance,
    }
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
