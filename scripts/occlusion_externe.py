#!/usr/bin/env python3
"""Validation externe sur DDR des cartes d'occlusion de `predict.py --explain`
(plan `docs/plans/occlusion_externe.md`, validé par le tuteur le 3 décembre 2026).

Deux étapes :

    # 1. cartes d'occlusion des 757 images de DDR (sans lire les masques ; reprend là où elle
    #    s'est arrêtée) : Green sur ce PC, RETFound sur GPU (notebooks/kaggle_occlusion_retfound.ipynb)
    python scripts/occlusion_externe.py cartes --ddr-root data/raw/ddr --modele RETFound-Green
    python scripts/occlusion_externe.py cartes --ddr-root <DDR> --modele RETFound --device cuda
    # 2. analyse, passage unique (masques de DDR)
    python scripts/occlusion_externe.py analyse --plan-valide 2026-12-03 --ddr-root data/raw/ddr

Méthode fixée par le plan : cartes calculées par `Predictor.explain` (le code de
`predict.py --explain`), logit de rétinopathie de la tête RFMiD servie, ramenées à 56×56
comme l'archive IDRiD puis à 224×224 comme l'analyse du 6 novembre. Par image : AUROC au
pixel contre l'union des lésions (MA, HE, EX, SE) sur la rétine, et AUROC de la carte
moyenne des autres images (référence de position). Images sans lésion exclues (AUROC non
définie), leur nombre est publié. IC à 95 % par bootstrap sur les images (1 000 tirages,
graine 42). Critère : Green, union des lésions, borne basse de l'écart Green − position > 0.
Chaque fichier de cartes enregistre l'empreinte de la liste des images (identifiant et
SHA-256 de chaque fichier) ; l'analyse refuse des cartes calculées sur d'autres images.
Refuse de réécrire `results/occlusion_externe.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hashlib  # noqa: E402

from scripts.localisation_externe import DDR_SPLITS, ddr_items, ddr_masks  # noqa: E402
from scripts.localization_analysis import SIZE, mean_ci, occlusion_scores  # noqa: E402
from src.data.fundus_preprocess import common_mask  # noqa: E402
from src.data.idrid_dataset import LESIONS  # noqa: E402
from src.eval.provenance import input_fingerprints, run_info  # noqa: E402
from src.explainability.localization import resize_map  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/occlusion_externe.md"
PROPOSED = date(2026, 12, 3)
SEED = 42
MAP_SIZE = 56  # comme results/localization/localization_*.npz
MODELS = {  # têtes de la mesure IDRiD (colonne DR identique à results/localization/dr_heads.npz)
    "RETFound-Green": (
        Path("heads/rfmid_green_head.pt"),
        Path("third_party/retfound_green/retfoundgreen_statedict.pth"),
    ),
    "RETFound": (
        Path("heads/rfmid_crop-mask_head.pt"),
        Path("third_party/retfound/checkpoints/RETFound_mae_natureCFP.pth"),
    ),
}
FILES = {"RETFound-Green": "green", "RETFound": "retfound"}
MAPS = Path("embeddings")
RESULT = Path("results/occlusion_externe.json")
KEYS = ("lesions", *LESIONS)


def maps_path(name: str) -> Path:
    return MAPS / f"ddr_occlusion_{FILES[name]}.npz"


def ddr_images(root: Path) -> list[tuple[str, Path]]:
    """(identifiant, image) dans l'ordre de `ddr_items`, sans les masques (calcul sur GPU)."""
    return [
        (f"ddr/{split}/{image.stem}", image)
        for split in DDR_SPLITS
        for image in sorted((root / "lesion_segmentation" / split / "image").glob("*.jpg"))
    ]


def images_digest(images: list[tuple[str, Path]]) -> str:
    h = hashlib.sha256()
    for key, path in images:
        h.update(f"{key} {file_fingerprint(path)}\n".encode())
    return h.hexdigest()


def save_maps(out: Path, done: dict, manifest: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        ids=np.array(done["ids"]),
        maps=np.stack(done["maps"]).astype(np.float32),
        logits=np.array(done["logits"], dtype=np.float32),
        manifest=np.array(json.dumps(manifest)),
    )


def step_maps(root: Path, models: list[str], device: str = "cpu", save_every: int = 25) -> None:
    from src.pipeline.inference import Predictor

    items = ddr_images(root)
    ids = [i for i, _ in items]
    digest = images_digest(items)
    print(f"{len(ids)} images, empreinte {digest}", flush=True)
    for name in models:
        head, checkpoint = MODELS[name]
        out = maps_path(name)
        done = {"ids": [], "maps": [], "logits": []}
        if out.exists():
            with np.load(out, allow_pickle=False) as z:
                done = {"ids": [str(i) for i in z["ids"]], "maps": list(z["maps"]), "logits": list(z["logits"])}
            if done["ids"] != ids[: len(done["ids"])]:
                raise ValueError(f"{out} : cartes non alignées sur les images de DDR")
        if len(done["ids"]) == len(ids):
            print(f"{name} : {out} complet")
            continue
        predictor = Predictor(head, checkpoint, device=device, trust_checkpoint=True if name == "RETFound" else None)
        fingerprints = input_fingerprints({"head": head, "checkpoint": checkpoint})
        t0 = time.time()
        for k in range(len(done["ids"]), len(ids)):
            result = predictor.explain(items[k][1], "DR")
            done["ids"].append(ids[k])
            done["maps"].append(resize_map(result["heat"], MAP_SIZE))
            done["logits"].append(result["logit"])
            if (k + 1) % save_every == 0 or k + 1 == len(ids):
                manifest = {"model": name, "device": device, "images_sha256": digest, "inputs": fingerprints}
                save_maps(out, done, {**manifest, "run": run_info()})
                print(f"{name} {k + 1}/{len(ids)} en {time.time() - t0:.0f} s", flush=True)


def binary_masks(masks: list[dict]) -> list[dict]:
    """Pixel de lésion = couverture > 0, comme les masques IDRiD (`localization_analysis.py`)."""
    return [{k: v > 0 for k, v in m.items()} for m in masks]


def report_for(maps_by_model: dict[str, np.ndarray], masks: list[dict], seed: int = SEED) -> dict:
    """AUROC au pixel, référence de position et enrichissement, par modèle et par lésion."""
    retina = common_mask(SIZE)
    rng = np.random.default_rng(seed)
    out, own = {}, {}
    for model, maps in maps_by_model.items():
        resized = np.stack([resize_map(m, SIZE) for m in maps])
        out[model] = {}
        for key in KEYS:
            s = occlusion_scores(resized, masks, key, retina)
            own[model, key] = s["own"]
            out[model][key] = {
                "images_without_lesion": int(np.isnan(s["own"]).sum()),
                "auroc": mean_ci(s["own"], rng),
                "auroc_other_images": mean_ci(s["other"], rng),
                "auroc_minus_other_images": mean_ci(s["own"] - s["other"], rng),
                "top5pct_enrichment": mean_ci(s["enrichment"], rng),
            }
    if {"RETFound-Green", "RETFound"} <= set(maps_by_model):
        out["green_minus_retfound"] = {
            key: mean_ci(own["RETFound-Green", key] - own["RETFound", key], rng) for key in KEYS
        }
    gap = out["RETFound-Green"]["lesions"]["auroc_minus_other_images"]
    out["criterion"] = "Green, union des lésions : borne basse de l'écart AUROC carte − position > 0"
    out["criterion_met"] = bool(gap["ci"] is not None and gap["ci"][0] > 0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["cartes", "analyse"])
    parser.add_argument("--ddr-root", type=Path, required=True)
    parser.add_argument("--plan-valide")
    parser.add_argument("--modele", choices=list(MODELS), action="append", help="cartes : modèle(s) à calculer")
    parser.add_argument("--device", default="cpu", help="cartes : cpu ou cuda")
    args = parser.parse_args()
    if args.step == "cartes":
        step_maps(args.ddr_root, args.modele or list(MODELS), args.device)
        return
    if not args.plan_valide or date.fromisoformat(args.plan_valide) < PROPOSED:
        raise SystemExit(f"--plan-valide (>= {PROPOSED}) est exigé")
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")
    items = ddr_items(args.ddr_root)
    ids = [i for i, _, _ in items]
    digest = images_digest([(i, image) for i, image, _ in items])
    maps, manifests = {}, {}
    for name in MODELS:
        with np.load(maps_path(name), allow_pickle=False) as z:
            if [str(i) for i in z["ids"]] != ids:
                raise ValueError(f"{name} : cartes incomplètes ou non alignées")
            maps[name] = z["maps"]
            manifests[name] = json.loads(str(z["manifest"]))
        if manifests[name]["images_sha256"] != digest:
            raise ValueError(f"{name} : cartes calculées sur d'autres images de DDR")
    report = {
        "plan": f"{PLAN}, validé par le tuteur le {args.plan_valide}",
        "run": run_info(),
        "maps": manifests,
        "ddr_images": len(ids),
        **report_for(maps, binary_masks(ddr_masks(items))),
    }
    RESULT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    g = report["RETFound-Green"]["lesions"]
    print("Green, lésions : AUROC", g["auroc"], "écart à la position", g["auroc_minus_other_images"])
    print("critère atteint :", report["criterion_met"], f"-> {RESULT}")


if __name__ == "__main__":
    main()
