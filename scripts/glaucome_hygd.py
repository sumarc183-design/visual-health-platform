#!/usr/bin/env python3
"""Tête glaucome sur un second site, HYGD (plan `docs/plans/glaucome_hygd.md`).

Tête locale du 27 novembre 2026, sans réapprentissage ; HYGD n'a jamais été lue par le projet.
1. Au seuil gelé : AUROC (critère : borne basse >= 0,80), sensibilité et spécificité.
2. Seuil adapté au site : même méthode que PAPILA (`scripts/adaptation_papila.py`), deux
   moitiés de patients croisées (critère : borne basse de la sensibilité >= 0,80).
Images liées à AIROGS par un quasi-doublon (cosinus >= 0,999) retirées avant tout score.
Passage unique : refuse de réécrire le rapport.

    python scripts/extract_embeddings.py --dataset hygd --data-root data/raw/hygd --out-dir embeddings \\
        --checkpoint third_party/retfound/checkpoints/RETFound_mae_natureCFP.pth
    python scripts/glaucome_hygd.py --hygd-root data/raw/hygd --airogs-root data/raw/airogs_lite \\
        --plan-valide AAAA-MM-JJ
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.adaptation_papila import CONTRACT, analyse  # noqa: E402
from scripts.glaucoma_head import (  # noqa: E402
    CRITERION_AUROC_LOW,
    HEAD,
    RESULT,
    airogs_table,
    confirm,
    cross_pairs,
)
from src.data.hygd_dataset import HYGDDataset  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.embedding_cache import file_fingerprint, load_embeddings  # noqa: E402

PLAN = "docs/plans/glaucome_hygd.md"
PROPOSED = date(2026, 12, 8)
OUTPUT = Path("results/glaucome_hygd.json")


def evaluate(y: np.ndarray, p: np.ndarray, groups: np.ndarray, frozen_threshold: float) -> dict:
    frozen = confirm(y, p, list(groups), frozen_threshold)
    return {
        "frozen": {
            **frozen,
            "criterion": f"borne basse de l'IC à 95 % de l'AUROC >= {CRITERION_AUROC_LOW}",
            "criterion_met": bool(frozen["ci"][0] >= CRITERION_AUROC_LOW),
        },
        "adaptation": analyse(y, p, groups, frozen_threshold),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hygd-root", type=Path, required=True)
    parser.add_argument("--airogs-root", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--plan-valide", required=True)
    args = parser.parse_args()
    if date.fromisoformat(args.plan_valide) < PROPOSED:
        raise SystemExit(f"--plan-valide doit être >= {PROPOSED}")
    if OUTPUT.exists():
        raise SystemExit(f"{OUTPUT} existe déjà : passage unique, rien n'est réécrit")
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    if file_fingerprint(HEAD) != contract["head_sha256"]:
        raise SystemExit(f"{HEAD} n'est pas la tête du contrat local")
    threshold = json.loads(RESULT.read_text(encoding="utf-8"))["threshold"]

    ds = HYGDDataset(args.hygd_root)
    X = load_embeddings(args.embeddings, "hygd", ds.image_keys)
    X_air = load_embeddings(args.embeddings, "airogs", airogs_table(args.airogs_root)["key"].tolist())
    linked = sorted({j for _, j in cross_pairs(X_air, X)})
    keep = ~np.isin(np.arange(len(ds)), linked)

    state = torch.load(HEAD, map_location="cpu", weights_only=True)
    with torch.no_grad():
        logits = torch.as_tensor(X, dtype=torch.float32) @ state["fc.weight"].T + state["fc.bias"]
    p = torch.sigmoid(logits)[:, 0].numpy()[keep]
    y, groups = ds.df["glaucoma"].to_numpy()[keep].astype(int), np.array(ds.groups)[keep]
    report = {
        "plan": f"{PLAN}, validé par Marc le {args.plan_valide}, avant tout calcul",
        "run": run_info(),
        "inputs": {
            "head_sha256": contract["head_sha256"],
            "labels_sha256": file_fingerprint(args.hygd_root / "Labels.csv"),
        },
        "excluded_duplicates_with_airogs": len(linked),
        **evaluate(y, p, groups, threshold),
    }
    OUTPUT.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("run", "inputs")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
