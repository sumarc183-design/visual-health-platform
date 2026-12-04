#!/usr/bin/env python3
"""Cartes de `predict.py --explain` : segmentation par case contre occlusion actuelle
(plan `docs/plans/cartes_explain.md`, validé par le tuteur le 4 décembre 2026).

Passage unique, après validation du plan :

    python scripts/cartes_explain.py --plan-valide AAAA-MM-JJ --ddr-root data/raw/ddr

Méthode fixée par le plan. Variante retenue au réglage (54 images d'apprentissage d'IDRiD
seulement) : régression logistique par case sur les tokens de RETFound-Green (grille 28×28,
C = 1, standardisation, `fit_cells`), apprise sur ces 54 images, cible = union des lésions
(MA, HE, EX, SE). Elle est comparée, sur les mêmes images, à l'occlusion actuelle
(cartes archivées de l'analyse IDRiD et du passage DDR du 4 décembre). Bases de test :
IDRiD test (27 images, aveugle pour Green) et DDR (757 images, non aveugle). Par image :
AUROC au pixel contre l'union des lésions sur la rétine, référence de position (carte
moyenne des autres images) et enrichissement 5 %. IC à 95 % par bootstrap sur les images
(1 000 tirages, graine 42). Critère principal : borne basse de l'écart apparié
« segmentation − occlusion » (AUROC au pixel, union des lésions) > 0 sur les deux bases.
Vérifie que tokens et cartes viennent du même checkpoint et des mêmes images ; refuse de
réécrire `results/cartes_explain.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.localisation_externe import ddr_items, ddr_masks, fit_cells, predict_cells  # noqa: E402
from scripts.localization_analysis import SIZE, lesion_target, load_masks, mean_ci, occlusion_scores  # noqa: E402
from scripts.occlusion_externe import binary_masks, images_digest  # noqa: E402
from src.data.fundus_preprocess import common_mask  # noqa: E402
from src.data.idrid_dataset import LESIONS  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.explainability.localization import resize_map  # noqa: E402

PLAN = "docs/plans/cartes_explain.md"
PROPOSED = date(2026, 12, 4)
SEED = 42
KEYS = ("lesions", *LESIONS)
IDRID_ARCHIVE = Path("results/localization/localization_green.npz")
DDR_TOKENS = Path("embeddings/ddr_localisation_green.npz")
DDR_OCCLUSION = Path("embeddings/ddr_occlusion_green.npz")
RESULT = Path("results/cartes_explain.json")


def segmentation_maps(train_tokens: np.ndarray, train_masks: list[dict], tokens: np.ndarray) -> np.ndarray:
    """Variante retenue : régression par case apprise sur l'union des lésions, cartes (n, SIZE, SIZE)."""
    retina = common_mask(SIZE)
    model = fit_cells(train_tokens, [lesion_target(m, "lesions") for m in train_masks], retina)
    return np.stack([resize_map(p, SIZE) for p in predict_cells(model, tokens)])


def compare(new: np.ndarray, occlusion: np.ndarray, masks: list[dict], seed: int = SEED) -> dict:
    """Par lésion : AUROC des deux cartes, écart apparié, écart à la position, enrichissement."""
    retina = common_mask(SIZE)
    rng = np.random.default_rng(seed)
    occlusion = np.stack([resize_map(m, SIZE) for m in occlusion])
    out = {}
    for key in KEYS:
        s_new = occlusion_scores(new, masks, key, retina)
        s_occ = occlusion_scores(occlusion, masks, key, retina)
        out[key] = {
            "images_without_lesion": int(np.isnan(s_new["own"]).sum()),
            "segmentation": {
                "auroc": mean_ci(s_new["own"], rng),
                "auroc_minus_other_images": mean_ci(s_new["own"] - s_new["other"], rng),
                "top5pct_enrichment": mean_ci(s_new["enrichment"], rng),
            },
            "occlusion": {
                "auroc": mean_ci(s_occ["own"], rng),
                "auroc_minus_other_images": mean_ci(s_occ["own"] - s_occ["other"], rng),
                "top5pct_enrichment": mean_ci(s_occ["enrichment"], rng),
            },
            "segmentation_minus_occlusion": mean_ci(s_new["own"] - s_occ["own"], rng),
        }
    gap = out["lesions"]["segmentation_minus_occlusion"]
    out["criterion_met"] = bool(gap["ci"] is not None and gap["ci"][0] > 0)
    return out


def idrid_base(idrid_root: Path) -> tuple[dict, dict]:
    """Tokens et masques d'apprentissage ; tokens, cartes d'occlusion et masques de test."""
    z = np.load(IDRID_ARCHIVE, allow_pickle=False)
    ids = np.array([str(i) for i in z["ids"]])
    masks = load_masks(idrid_root)
    train, test = z["splits"] == "train", z["splits"] == "test"
    fit = {"tokens": z["tokens"][train], "masks": [masks[i] for i in ids[train]]}
    evaluate = {
        "ids": list(ids[test]),
        "tokens": z["tokens"][test],
        "occlusion": z["maps"][test],
        "masks": [masks[i] for i in ids[test]],
        "manifest": json.loads(str(z["manifest"])),
    }
    return fit, evaluate


def ddr_base(ddr_root: Path, checkpoint_sha256: str) -> dict:
    items = ddr_items(ddr_root)
    ids = [i for i, _, _ in items]
    with np.load(DDR_TOKENS, allow_pickle=False) as t, np.load(DDR_OCCLUSION, allow_pickle=False) as o:
        if [str(i) for i in t["ids"]] != ids or [str(i) for i in o["ids"]] != ids:
            raise ValueError("DDR : tokens ou cartes non alignés sur les images")
        if json.loads(str(t["manifest"]))["checkpoint_sha256"] != checkpoint_sha256:
            raise ValueError("DDR : tokens d'un autre checkpoint que ceux d'IDRiD")
        if json.loads(str(o["manifest"]))["images_sha256"] != images_digest([(i, p) for i, p, _ in items]):
            raise ValueError("DDR : cartes d'occlusion calculées sur d'autres images")
        tokens, occlusion = t["tokens"], o["maps"]
    return {"ids": ids, "tokens": tokens, "occlusion": occlusion, "masks": binary_masks(ddr_masks(items))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan-valide", required=True)
    parser.add_argument("--ddr-root", type=Path, required=True)
    parser.add_argument("--idrid-root", type=Path, default=Path("data/raw/idrid_segmentation"))
    args = parser.parse_args()
    if date.fromisoformat(args.plan_valide) < PROPOSED:
        raise SystemExit(f"--plan-valide doit être >= {PROPOSED}")
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")
    fit, idrid = idrid_base(args.idrid_root)
    ddr = ddr_base(args.ddr_root, idrid["manifest"]["checkpoint_sha256"])
    report = {"plan": f"{PLAN}, validé par le tuteur le {args.plan_valide}", "run": run_info(), "bases": {}}
    for name, base in (("IDRiD test", idrid), ("DDR", ddr)):
        new = segmentation_maps(fit["tokens"], fit["masks"], base["tokens"])
        report["bases"][name] = {"images": len(base["ids"]), **compare(new, base["occlusion"], base["masks"])}
    report["criterion"] = "borne basse de l'écart segmentation − occlusion > 0 sur IDRiD test et DDR"
    report["criterion_met"] = all(b["criterion_met"] for b in report["bases"].values())
    RESULT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v["lesions"]["segmentation_minus_occlusion"] for k, v in report["bases"].items()}, indent=2))


if __name__ == "__main__":
    main()
