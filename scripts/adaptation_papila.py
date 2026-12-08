#!/usr/bin/env python3
"""Adapter le seuil du glaucome à un nouveau site : PAPILA (plan `docs/plans/adaptation_papila.md`).

Tête locale du 27 novembre 2026 et embeddings du cache, sans réapprentissage. Yeux suspects
exclus. Deux moitiés de patients croisées (graine 42) : le seuil choisi sur l'une (règle du
seuil gelé, sensibilité 0,90 par œil) est appliqué à l'autre. Critère : borne basse de la
sensibilité au seuil adapté >= 0,80. Descriptif : seuil choisi sur 25, 50 et 100 patients
(500 tirages), mesuré sur les autres. Avant l'analyse, le script doit retrouver les chiffres
du 27 novembre au seuil gelé. Passage unique : refuse de réécrire le rapport.

    python scripts/adaptation_papila.py --papila-root <PAPILA> --plan-valide AAAA-MM-JJ
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.glaucoma_head import HEAD, RESULT, SEED, TARGET_SENSITIVITY, confirm, papila_table  # noqa: E402
from src.eval.decision import choose_threshold  # noqa: E402
from src.eval.metrics import rate_ci  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.embedding_cache import file_fingerprint, load_embeddings  # noqa: E402

PLAN = "docs/plans/adaptation_papila.md"
PROPOSED = date(2026, 12, 8)
CONTRACT = Path("results/glaucoma_head_contract.json")
OUTPUT = Path("results/adaptation_papila.json")
CRITERION_SENSITIVITY = 0.80
SIZES, DRAWS = (25, 50, 100), 500


def split_patients(y: np.ndarray, groups: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Masque de la moitié A : patients stratifiés selon la présence d'un œil glaucomateux."""
    patients = np.unique(groups)
    affected = np.array([y[groups == g].max() for g in patients])
    half_a, _ = train_test_split(patients, test_size=0.5, stratify=affected, random_state=seed)
    return np.isin(groups, half_a)


def rates(y: np.ndarray, decided: np.ndarray, groups: np.ndarray) -> dict:
    members = list(groups)
    return {
        "sensitivity": float(decided[y == 1].mean()),
        "sensitivity_ci": rate_ci(y, decided, members, positive=True, seed=SEED),
        "specificity": float((~decided[y == 0]).mean()),
        "specificity_ci": rate_ci(y, decided, members, positive=False, seed=SEED),
    }


def sample_size_curve(y: np.ndarray, p: np.ndarray, groups: np.ndarray, seed: int = SEED) -> dict:
    """Seuil choisi sur n patients tirés au hasard, mesuré sur tous les autres."""
    rng = np.random.default_rng(seed)
    patients = np.unique(groups)
    out = {}
    for n in SIZES:
        sens, spec, failed = [], [], 0
        for _ in range(DRAWS):
            tune = np.isin(groups, rng.choice(patients, size=n, replace=False))
            threshold = choose_threshold(y[tune], p[tune], "sensitivity", TARGET_SENSITIVITY)
            if not np.isfinite(threshold):  # aucun glaucome dans le tirage
                failed += 1
                continue
            decided = p[~tune] >= threshold
            sens.append(decided[y[~tune] == 1].mean())
            spec.append((~decided[y[~tune] == 0]).mean())
        out[str(n)] = {
            "median_sensitivity": float(np.median(sens)),
            "sensitivity_p5_p95": [float(v) for v in np.percentile(sens, [5, 95])],
            "median_specificity": float(np.median(spec)),
            "share_at_least_0_80": float(np.sum(np.array(sens) >= CRITERION_SENSITIVITY) / DRAWS),
            "draws_without_glaucoma": failed,
        }
    return out


def analyse(y: np.ndarray, p: np.ndarray, groups: np.ndarray, frozen_threshold: float) -> dict:
    in_a = split_patients(y, groups)
    threshold_a = choose_threshold(y[in_a], p[in_a], "sensitivity", TARGET_SENSITIVITY)
    threshold_b = choose_threshold(y[~in_a], p[~in_a], "sensitivity", TARGET_SENSITIVITY)
    adapted = rates(y, p >= np.where(in_a, threshold_b, threshold_a), groups)
    return {
        "halves": {
            name: {
                "patients": int(len(np.unique(groups[m]))),
                "eyes": int(m.sum()),
                "glaucoma": int(y[m].sum()),
                "threshold_chosen_here": float(t),
            }
            for name, m, t in (("a", in_a, threshold_a), ("b", ~in_a, threshold_b))
        },
        "frozen_threshold": frozen_threshold,
        "at_adapted_threshold": adapted,
        "at_frozen_threshold": rates(y, p >= frozen_threshold, groups),
        "sample_size_curve": sample_size_curve(y, p, groups),
        "criterion": f"borne basse de la sensibilité au seuil adapté >= {CRITERION_SENSITIVITY}",
        "criterion_met": bool(adapted["sensitivity_ci"][0] >= CRITERION_SENSITIVITY),
    }


def check_reproduction(measured: dict, published: dict) -> None:
    """Mêmes effectifs et mêmes chiffres que le 27 novembre, sinon arrêt."""
    for key in ("n_eyes", "n_glaucoma", "n_patients"):
        if measured[key] != published[key]:
            raise SystemExit(f"{key} : {measured[key]} au lieu de {published[key]}")
    for key in ("auroc", "sensitivity", "specificity"):
        if abs(measured[key] - published[key]) > 1e-6:
            raise SystemExit(f"{key} : {measured[key]} au lieu de {published[key]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--papila-root", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--plan-valide", required=True)
    args = parser.parse_args()
    if date.fromisoformat(args.plan_valide) < PROPOSED:
        raise SystemExit(f"--plan-valide doit être >= {PROPOSED}")
    if OUTPUT.exists():
        raise SystemExit(f"{OUTPUT} existe déjà : passage unique, rien n'est réécrit")
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    published = json.loads(RESULT.read_text(encoding="utf-8"))
    if file_fingerprint(HEAD) != contract["head_sha256"]:
        raise SystemExit(f"{HEAD} n'est pas la tête du contrat local")
    table = papila_table(args.papila_root)
    X = load_embeddings(args.embeddings, "papila", table["key"].tolist())
    state = torch.load(HEAD, map_location="cpu", weights_only=True)
    with torch.no_grad():
        logits = torch.as_tensor(X, dtype=torch.float32) @ state["fc.weight"].T + state["fc.bias"]
    label = table["glaucoma"].to_numpy()
    keep = label != -1
    y, groups = label[keep].astype(int), table["patient"].to_numpy().astype(str)[keep]
    p = torch.sigmoid(logits)[:, 0].numpy()[keep]
    check_reproduction(confirm(y, p, list(groups), published["threshold"]), published["papila"]["main"])
    report = {
        "plan": f"{PLAN}, validé par Marc le {args.plan_valide}, avant tout calcul",
        "run": run_info(),
        "inputs": {"head_sha256": contract["head_sha256"], "published_result_sha256": file_fingerprint(RESULT)},
        **analyse(y, p, groups, published["threshold"]),
    }
    OUTPUT.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("run", "inputs")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
