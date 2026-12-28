#!/usr/bin/env python3
"""Écrit le seuil « à adresser » de K1, lié à sa tête servie (décision 2 du 23 décembre).

Même règle que les « seuils B » de `scripts/k1_a_adresser.py` (plan `docs/plans/k1_a_adresser.md`) :
sensibilité 0,90 sur les stades ≥ 2 de la validation EyePACS de K1 (998 images, coupée par patient),
`choose_threshold`. Le script vérifie qu'il redonne le seuil publié dans `results/k1_a_adresser.json`
avant d'écrire quoi que ce soit : aucun nouveau réglage, aucune nouvelle base lue.

    python scripts/save_k1_referable.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.green_analysis import external_labels  # noqa: E402
from scripts.k1_depistage import K1_VALIDATION, TARGET  # noqa: E402
from scripts.modele_classique import check_split, eyepacs_split  # noqa: E402
from src.eval.decision import choose_threshold  # noqa: E402
from src.models.classifier_head import head_sha256  # noqa: E402
from src.pipeline.referable import CRITERION, FINDING, SCHEMA, ReferableThreshold  # noqa: E402

REFERABLE = 2  # stade EyePACS ≥ 2 : rétinopathie modérée ou plus
PUBLISHED = Path("results/k1_a_adresser.json")


def referable_report(head_path: Path, embeddings: Path) -> dict:
    """Seuil « à adresser » de K1 et ses mesures sur la validation EyePACS, lié à la tête."""
    eye = external_labels(embeddings, "eyepacs")
    grade = eye["diagnosis"].to_numpy()
    _, held = eyepacs_split((grade >= 1).astype(np.float32), list(eye["group"]))
    check_split(held)
    with np.load(K1_VALIDATION) as validation:
        if list(validation["keys"]) != list(eye["key"].iloc[held]):
            raise SystemExit("K1 et la tête servie n'ont pas la même coupe d'EyePACS")
        p = validation["p"].astype(np.float64)
    referable = grade[held] >= REFERABLE
    threshold = float(choose_threshold(referable.astype(int), p, "sensitivity", TARGET))
    published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    expected = published["thresholds_fixed_on_eyepacs_validation"]["B_referable"]["K1"]
    if abs(threshold - expected) > 1e-12:
        raise SystemExit(f"seuil {threshold} différent du seuil publié {expected} ({PUBLISHED})")
    decided = p >= threshold
    head = torch.load(head_path, map_location="cpu", weights_only=True)
    return {
        "schema": SCHEMA,
        "finding": FINDING,
        "criterion": CRITERION,
        "head_file": head_path.name,
        "head_sha256": head_sha256(head["state_dict"]),
        "threshold": threshold,
        "target_sensitivity": TARGET,
        "threshold_from": f"validation EyePACS de K1 ({len(held)} images, coupée par patient), stades ≥ {REFERABLE}",
        "eyepacs_validation": {
            "images": int(len(held)),
            "referable": int(referable.sum()),
            "sensitivity_referable": float(decided[referable].mean()),
            "specificity_not_referable": float((~decided[~referable]).mean()),
        },
        "same_as": f"{PUBLISHED.as_posix()} (seuil B de K1)",
        "plan": "docs/plans/k1_a_adresser.md",
        "status": "repère exploratoire : seuil non servi par le plan, servi après accord (décision 2)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--head", type=Path, default=Path("heads/dr_screening_k1_head.pt"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--out", type=Path, default=Path("results/decision_dr_screening_k1_referable.json"))
    args = parser.parse_args()
    report = referable_report(args.head, args.embeddings)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    ReferableThreshold(args.out, report["head_sha256"])  # relu comme le service le lira
    print(f"Seuil « à adresser » {report['threshold']:.4f} : {args.out}")


if __name__ == "__main__":
    main()
