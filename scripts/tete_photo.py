"""Tête « photo » : apprise sur PAD-UFES-20, testée sur DDI (plan `docs/plans/tete_photo.md`).

Passage unique, après validation du plan par le tuteur :

    python scripts/tete_photo.py --plan-valide AAAA-MM-JJ --pad-root data/raw/pad_ufes20 --ddi-root data/raw/ddi

- Représentations PanDerm-Large lues dans les caches existants (aucun nouveau calcul
  d'image si les caches sont complets).
- PAD-UFES-20 découpée par patient (quasi-doublons fusionnés) : 70 % apprentissage, 15 %
  validation (choix du seuil, sensibilité 0,90), 15 % test interne.
- DDI : test externe ; les images liées à PAD-UFES-20 (cosinus >= 0,999) en sont retirées.
- Critère principal : sur DDI, borne basse de l'IC de l'écart tête photo − tête P (AUROC
  malin) > 0 et AUROC de la tête photo >= 0,70.

Refuse de réécrire `results/tete_photo.json`. La tête est sauvegardée en local
(`results/tete_photo_head.pt`, non versionnée) jusqu'à une décision du tuteur.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.doublons_inter_bases import cross_pairs  # noqa: E402
from scripts.pad_ufes20_skin import CANCER, EVALUATED, cancer_score, targets  # noqa: E402
from scripts.photos_cliniques import (  # noqa: E402
    CHECKPOINT,
    HEAD,
    TONE_GROUPS,
    ddi_table,
    embed_images,
    group_difference,
    transfer_scores,
)
from src.eval.decision import choose_threshold, decision_metrics  # noqa: E402
from src.eval.duplicates import NEAR_DUPLICATE_COSINE, independent_groups  # noqa: E402
from src.eval.metrics import auroc_ci, paired_bootstrap_diff, rate_ci  # noqa: E402
from src.eval.provenance import input_fingerprints, run_info  # noqa: E402
from src.models.classifier_head import fit_head, sigmoid_scores  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.served_head import load_served_head  # noqa: E402

PLAN = "docs/plans/tete_photo.md"
PROPOSED = date(2026, 12, 1)
SEED, N_BOOT, SPLIT_SEED = 42, 1000, 0
TARGET_SENSITIVITY = 0.90
MIN_AUROC = 0.70
RESULT = Path("results/tete_photo.json")
HEAD_OUT = Path("results/tete_photo_head.pt")
PAD_CACHE = Path("embeddings/pad_ufes20_panderm_large.npz")
DDI_CACHE = Path("embeddings/ddi_panderm_large.npz")


def split_by_group(groups: list[str], seed: int = SPLIT_SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices apprentissage / validation / test (70 / 15 / 15 %), aucun groupe partagé."""
    idx = np.arange(len(groups))
    g = np.asarray(groups)
    rest, test = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(idx, groups=g))
    fit, val = next(GroupShuffleSplit(1, test_size=0.15 / 0.85, random_state=seed).split(rest, groups=g[rest]))
    return rest[fit], rest[val], test


def evaluate(y: np.ndarray, p: np.ndarray, groups: list[str], threshold: float) -> dict:
    """AUROC (IC par groupe, graine 42), sensibilité et spécificité au seuil figé."""
    decided = p >= threshold
    m = decision_metrics(y, p, threshold)
    return {
        "images": int(len(y)),
        "positives": int(y.sum()),
        **auroc_ci(y, p, groups, seed=SEED),
        "sensitivity": m["sensitivity"],
        "sensitivity_ci": rate_ci(y, decided, groups, positive=True, seed=SEED),
        "specificity": m["specificity"],
        "specificity_ci": rate_ci(y, decided, groups, positive=False, seed=SEED),
    }


def criterion_met(gap: dict, auroc: float) -> bool:
    """Critère principal : borne basse de l'écart > 0 et AUROC >= 0,70."""
    return bool(gap["ci"][0] > 0 and auroc >= MIN_AUROC)


def load_pad(root: Path) -> tuple[pd.DataFrame, np.ndarray]:
    meta = pd.read_csv(root / "metadata.csv")
    paths = {p.name: p for p in root.rglob("*.png")}
    if missing := set(meta["img_id"]) - set(paths):
        raise FileNotFoundError(f"{len(missing)} images PAD-UFES-20 absentes")
    keys = [f"pad_ufes20/{i}" for i in meta["img_id"]]
    return meta, embed_images(keys, [paths[i] for i in meta["img_id"]], list(meta["patient_id"]), PAD_CACHE)


def load_ddi(root: Path) -> tuple[pd.DataFrame, np.ndarray]:
    meta = ddi_table(root)
    images = root / "images" if (root / "images").is_dir() else root
    paths = [images / f for f in meta["DDI_file"]]
    if absent := [p.name for p in paths if not p.is_file()]:
        raise FileNotFoundError(f"{len(absent)} images DDI absentes")
    keys = [f"ddi/{f}" for f in meta["DDI_file"]]
    return meta, embed_images(keys, paths, keys, DDI_CACHE)


def run(meta_pad: pd.DataFrame, X_pad: np.ndarray, meta_ddi: pd.DataFrame, X_ddi: np.ndarray, served) -> tuple:
    # Doublons PAD-UFES-20 / DDI : retirés du test externe.
    linked = sorted({i for i, _ in cross_pairs(X_ddi, X_pad, NEAR_DUPLICATE_COSINE)})
    keep = np.setdiff1d(np.arange(len(meta_ddi)), linked)
    meta_ddi, X_ddi = meta_ddi.iloc[keep].reset_index(drop=True), X_ddi[keep]

    groups_pad, pad_pairs = independent_groups(X_pad, list(meta_pad["patient_id"]))
    fit, val, test = split_by_group(groups_pad)
    y_pad = targets(meta_pad["diagnostic"])
    with contextlib.redirect_stdout(io.StringIO()):
        head = fit_head(X_pad[fit], y_pad[fit], seed=SEED)
    y_cancer = y_pad[:, [EVALUATED.index(c) for c in CANCER]].max(axis=1)
    p_pad = cancer_score(sigmoid_scores(head, X_pad))
    threshold = choose_threshold(y_cancer[val], p_pad[val], policy="sensitivity", target=TARGET_SENSITIVITY)
    g_pad = np.asarray(groups_pad)

    keys_ddi = [f"ddi/{f}" for f in meta_ddi["DDI_file"]]
    groups_ddi, ddi_pairs = independent_groups(X_ddi, keys_ddi)
    y_ddi = meta_ddi["malignant"].to_numpy()
    p_photo = cancer_score(sigmoid_scores(head, X_ddi))
    p_served = cancer_score(transfer_scores(served, X_ddi))
    gap = paired_bootstrap_diff(
        y_ddi[:, None], p_served[:, None], p_photo[:, None], ["malin"], groups_ddi, N_BOOT, SEED
    )["malin"]
    tone = meta_ddi["tone"].to_numpy()
    external = evaluate(y_ddi, p_photo, groups_ddi, threshold)
    out = {
        "pad": {
            "images": len(meta_pad),
            "near_duplicate_pairs": pad_pairs,
            "split": {"fit": len(fit), "validation": len(val), "test": len(test)},
            "threshold": float(threshold),
            "test": evaluate(y_cancer[test], p_pad[test], list(g_pad[test]), threshold),
        },
        "ddi": {
            "removed_linked_to_pad": len(linked),
            "near_duplicate_pairs": ddi_pairs,
            "photo_head": external,
            "served_head_auroc": auroc_ci(y_ddi, p_served, groups_ddi, seed=SEED),
            "gap_photo_minus_served": gap,
            "by_tone": {
                t: evaluate(y_ddi[tone == t], p_photo[tone == t], list(np.asarray(groups_ddi)[tone == t]), threshold)
                for t in TONE_GROUPS.values()
            },
            "v_vi_minus_i_ii": group_difference(y_ddi, p_photo, groups_ddi, tone == "I-II", tone == "V-VI"),
        },
        "criterion": f"DDI : borne basse de l'écart tête photo − tête P > 0 et AUROC >= {MIN_AUROC}",
        "criterion_met": criterion_met(gap, external["auroc"]),
    }
    return out, head


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan-valide", required=True, help="date de validation du plan par le tuteur (AAAA-MM-JJ)")
    parser.add_argument("--pad-root", type=Path, required=True)
    parser.add_argument("--ddi-root", type=Path, required=True)
    args = parser.parse_args()
    validated = date.fromisoformat(args.plan_valide)
    if validated < PROPOSED:
        raise SystemExit("date de validation antérieure à la proposition du plan")
    if RESULT.exists() or HEAD_OUT.exists():
        raise SystemExit(f"{RESULT} ou {HEAD_OUT} existe déjà : passage unique, rien n'est réécrit")
    meta_pad, X_pad = load_pad(args.pad_root)
    meta_ddi, X_ddi = load_ddi(args.ddi_root)
    served = load_served_head(HEAD, file_fingerprint(CHECKPOINT))
    result, head = run(meta_pad, X_pad, meta_ddi, X_ddi, served)
    torch.save(head.state_dict(), HEAD_OUT)
    report = {
        "plan": f"{PLAN}, validé par le tuteur le {validated.isoformat()}",
        "near_duplicate_cosine": NEAR_DUPLICATE_COSINE,
        "run": run_info(),
        "inputs": input_fingerprints(
            {"served_head": HEAD, "checkpoint": CHECKPOINT, "pad": meta_pad, "pad_embeddings": X_pad}
            | {"ddi": meta_ddi, "ddi_embeddings": X_ddi}
        ),
        "photo_head_sha256": file_fingerprint(HEAD_OUT),
        **result,
    }
    RESULT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("run", "inputs")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
