#!/usr/bin/env python3
"""Critère secondaire du plan `docs/plans/cartes_explain.md` : TJDR (113 images de test,
hôpital Tongji), base aveugle pour RETFound-Green. Déclarée dans le plan le 4 décembre 2026,
après validation et avant tout calcul.

    # 1. tokens et cartes d'occlusion de Green (sans lire les masques ; reprend là où elle s'est arrêtée)
    python scripts/cartes_explain_tjdr.py cartes --tjdr-root data/raw/tjdr
    # 2. passage unique, après `scripts/cartes_explain.py`
    python scripts/cartes_explain_tjdr.py analyse --plan-valide 2026-12-04 --tjdr-root data/raw/tjdr

Même méthode que les deux premières bases : segmentation par case apprise sur les 54 images
d'apprentissage d'IDRiD, occlusion de `predict.py --explain` (Green, logit de rétinopathie),
comparaison appariée par image (`compare`). Images presque identiques (cosinus des tokens
moyens >= 0,999) à une image de DDR ou d'IDRiD : retirées, leur nombre publié. Masques TJDR :
image en palette, 1 = EX, 2 = HE, 3 = MA, 4 = SE (article TJDR, arXiv 2312.15389).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cartes_explain import DDR_TOKENS, IDRID_ARCHIVE, RESULT, compare, idrid_base, segmentation_maps  # noqa: E402
from scripts.doublons_inter_bases import cross_pairs  # noqa: E402
from scripts.localisation_externe import CHECKPOINTS  # noqa: E402
from scripts.localization_analysis import SIZE  # noqa: E402
from scripts.occlusion_externe import MAP_SIZE, MODELS, images_digest  # noqa: E402
from src.data.fundus_preprocess import crop_mask, crop_mask_annotation  # noqa: E402
from src.eval.duplicates import NEAR_DUPLICATE_COSINE  # noqa: E402
from src.eval.provenance import input_fingerprints, run_info  # noqa: E402
from src.explainability.localization import MODELS as TOKEN_MODELS  # noqa: E402
from src.explainability.localization import FrozenClassifier, resize_map  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PROPOSED = date(2026, 12, 4)
NAME = "RETFound-Green"
TJDR_LABELS = {"EX": 1, "HE": 2, "MA": 3, "SE": 4}
CACHE = Path("embeddings/tjdr_cartes_green.npz")
RESULT_TJDR = Path("results/cartes_explain_tjdr.json")


def tjdr_items(root: Path) -> list[tuple[str, Path, Path]]:
    images = sorted((root / "test" / "image").glob("*.png"))
    items = [(f"tjdr/test/{p.stem}", p, root / "test" / "annotation" / p.name) for p in images]
    if not items or any(not a.exists() for _, _, a in items):
        raise ValueError(f"{root} : images ou annotations de test TJDR manquantes")
    return items


def label_masks(labels: np.ndarray) -> dict[str, np.ndarray]:
    """Carte d'étiquettes TJDR -> masque booléen par lésion."""
    return {lesion: labels == value for lesion, value in TJDR_LABELS.items()}


def tjdr_masks(items) -> list[dict[str, np.ndarray]]:
    out = []
    for _, image_path, annotation_path in items:
        with Image.open(image_path) as image, Image.open(annotation_path) as annotation:
            if annotation.mode != "P":
                raise ValueError(f"{annotation_path} : palette attendue, {annotation.mode} lu")
            masks = label_masks(np.asarray(annotation))
            out.append({k: crop_mask_annotation(image.convert("RGB"), m, SIZE) > 0 for k, m in masks.items()})
    return out


def step_maps(root: Path, save_every: int = 10) -> None:
    from src.pipeline.inference import Predictor

    items = tjdr_items(root)
    ids = [i for i, _, _ in items]
    digest = images_digest([(i, p) for i, p, _ in items])
    heads = np.load(IDRID_ARCHIVE.parent / "dr_heads.npz")
    archive_manifest = json.loads(str(np.load(IDRID_ARCHIVE)["manifest"]))
    if file_fingerprint(IDRID_ARCHIVE.parent / "dr_heads.npz") != archive_manifest["dr_heads_sha256"]:
        raise ValueError("têtes de rétinopathie différentes de celles de l'archive IDRiD")
    done = {"ids": [], "tokens": [], "maps": [], "logits": []}
    if CACHE.exists():
        with np.load(CACHE, allow_pickle=False) as z:
            done = {k: [str(i) for i in z[k]] if k == "ids" else list(z[k]) for k in done}
        if done["ids"] != ids[: len(done["ids"])]:
            raise ValueError(f"{CACHE} : non aligné sur les images de TJDR")
    head, checkpoint = MODELS[NAME]
    predictor = Predictor(head, checkpoint, device="cpu")
    tokenizer = FrozenClassifier(NAME, CHECKPOINTS[NAME], heads["green_weight"], float(heads["green_bias"]), trust=True)
    size = TOKEN_MODELS[NAME]["image_size"]
    manifest = {
        "model": NAME,
        "images_sha256": digest,
        "checkpoint_sha256": file_fingerprint(CHECKPOINTS[NAME]),
        "inputs": input_fingerprints({"head": head, "checkpoint": checkpoint}),
    }
    t0 = time.time()
    for k in range(len(done["ids"]), len(ids)):
        with Image.open(items[k][1]) as image:
            array = crop_mask(image.convert("RGB"), size)
        x = torch.from_numpy(array.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        result = predictor.explain(items[k][1], "DR")
        done["ids"].append(ids[k])
        done["tokens"].append(tokenizer.tokens(x)[0].numpy().astype(np.float32))
        done["maps"].append(resize_map(result["heat"], MAP_SIZE))
        done["logits"].append(result["logit"])
        if (k + 1) % save_every == 0 or k + 1 == len(ids):
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                CACHE,
                ids=np.array(done["ids"]),
                tokens=np.stack(done["tokens"]),
                maps=np.stack(done["maps"]).astype(np.float32),
                logits=np.array(done["logits"], dtype=np.float32),
                manifest=np.array(json.dumps({**manifest, "run": run_info()})),
            )
            print(f"{k + 1}/{len(ids)} en {time.time() - t0:.0f} s", flush=True)


def linked_to(tokens: np.ndarray, references: list[np.ndarray]) -> list[int]:
    """Indices d'images presque identiques à une image d'une base de référence."""
    emb = tokens.mean(axis=1)
    return sorted({i for ref in references for i, _ in cross_pairs(emb, ref.mean(axis=1), NEAR_DUPLICATE_COSINE)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["cartes", "analyse"])
    parser.add_argument("--tjdr-root", type=Path, required=True)
    parser.add_argument("--plan-valide")
    parser.add_argument("--idrid-root", type=Path, default=Path("data/raw/idrid_segmentation"))
    args = parser.parse_args()
    if args.step == "cartes":
        step_maps(args.tjdr_root)
        return
    if not args.plan_valide or date.fromisoformat(args.plan_valide) < PROPOSED:
        raise SystemExit(f"--plan-valide (>= {PROPOSED}) est exigé")
    if RESULT_TJDR.exists():
        raise SystemExit(f"{RESULT_TJDR} existe déjà : passage unique, rien n'est réécrit")
    if not RESULT.exists():
        raise SystemExit(f"{RESULT} d'abord : le plan calcule TJDR après IDRiD test et DDR")
    items = tjdr_items(args.tjdr_root)
    with np.load(CACHE, allow_pickle=False) as z:
        manifest = json.loads(str(z["manifest"]))
        if [str(i) for i in z["ids"]] != [i for i, _, _ in items]:
            raise ValueError("cartes TJDR incomplètes ou non alignées")
        tokens, occlusion = z["tokens"], z["maps"]
    if manifest["images_sha256"] != images_digest([(i, p) for i, p, _ in items]):
        raise ValueError("cartes calculées sur d'autres images de TJDR")
    fit, idrid = idrid_base(args.idrid_root)
    if manifest["checkpoint_sha256"] != idrid["manifest"]["checkpoint_sha256"]:
        raise ValueError("tokens TJDR d'un autre checkpoint que ceux d'IDRiD")
    with np.load(DDR_TOKENS, allow_pickle=False) as t:
        ddr_tokens = t["tokens"]
    all_idrid = np.concatenate([fit["tokens"], idrid["tokens"]])
    removed = linked_to(tokens, [ddr_tokens, all_idrid])
    keep = np.setdiff1d(np.arange(len(items)), removed)
    masks = tjdr_masks([items[i] for i in keep])
    new = segmentation_maps(fit["tokens"], fit["masks"], tokens[keep])
    report = {
        "plan": "docs/plans/cartes_explain.md (critère secondaire, TJDR déclaré le 2026-12-04), "
        f"validé par le tuteur le {args.plan_valide}",
        "run": run_info(),
        "maps": manifest,
        "images": len(items),
        "removed_near_duplicates_of_ddr_or_idrid": [items[i][0] for i in removed],
        "images_analysed": len(keep),
        **compare(new, occlusion[keep], masks),
    }
    report["criterion"] = "secondaire : borne basse de l'écart segmentation − occlusion > 0 sur TJDR"
    RESULT_TJDR.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["lesions"]["segmentation_minus_occlusion"], indent=2), len(keep), "images")


if __name__ == "__main__":
    main()
