#!/usr/bin/env python3
"""Le routeur de modalité reconnaît-il une photo de peau qui n'est pas une dermoscopie ?

Plan : `docs/plans/routeur_photos_peau.md` (validé par le tuteur le 2 décembre 2026, avant
tout calcul). Routeur servi (`heads/modality_router_v2.pt`, DINOv2-B figé, seuil de confiance
0,9) appliqué tel quel, sans réglage, à trois sources de photos de peau déjà sur le poste
(PAD-UFES-20, photos cliniques de MILK10k, DDI) et à 500 dermoscopies du test ISIC 2019
(contrôle de non-régression). Passage unique : le rapport existant n'est jamais écrasé.

Critère : pour chacune des trois sources, borne haute de l'IC à 95 % (bootstrap sur les
groupes, 1 000 tirages, graine 42) de la part envoyée à la dermoscopie au plus 10 %, et
rappel de la dermoscopie d'au moins 0,95 sur le contrôle ISIC.

Exemple :
    python scripts/routeur_photos_peau.py --plan-valide 2026-12-02
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.photos_cliniques import TONE_GROUPS, ddi_table  # noqa: E402
from scripts.tete_photo_multisources import milk_clinical  # noqa: E402
from scripts.train_modality_router_v2 import Item, embed  # noqa: E402
from src.data.isic_dataset import SKIN_TRANSFORM  # noqa: E402
from src.eval.metrics import _group_resamples  # noqa: E402
from src.eval.provenance import input_fingerprints, run_info  # noqa: E402
from src.models.embedding_cache import EmbeddingCache, file_fingerprint  # noqa: E402
from src.models.timm_backbones import DINOV2_IMAGE_SIZE, DINOv2Backbone  # noqa: E402
from src.pipeline.modality_classifier import MODALITIES, ModalityHead  # noqa: E402

PHOTO_SOURCES = ("pad_ufes20", "milk10k_clinical", "ddi")
MAX_TO_DERMOSCOPY = 0.10
MIN_ISIC_RECALL = 0.95
N_ISIC = 500
SEED = 42


def items_for(keys: list[str], paths: list[Path], groups: list[str]) -> list[Item]:
    return [
        Item(k, g, lambda p=p: Image.open(p), lambda p=p: file_fingerprint(p))
        for k, p, g in zip(keys, paths, groups, strict=True)
    ]


def pad_items(root: Path) -> list[Item]:
    meta = pd.read_csv(root / "metadata.csv")
    paths = {p.name: p for p in root.rglob("*.png")}
    if missing := set(meta["img_id"]) - set(paths):
        raise FileNotFoundError(f"{len(missing)} images PAD-UFES-20 absentes")
    keys = [f"pad_ufes20/{i}" for i in meta["img_id"]]
    return items_for(keys, [paths[i] for i in meta["img_id"]], [f"pad/{g}" for g in meta["patient_id"]])


def milk_items(root: Path) -> list[Item]:
    meta = milk_clinical(root)
    paths = [root / "images" / f"{i}.jpg" for i in meta["isic_id"]]
    if absent := [p.name for p in paths if not p.is_file()]:
        raise FileNotFoundError(f"{len(absent)} photos MILK10k absentes")
    keys = [f"milk10k_clinical/{i}" for i in meta["isic_id"]]
    return items_for(keys, paths, [f"milk/{g}" for g in meta["lesion_id"]])


def ddi_items(root: Path) -> tuple[list[Item], list[str]]:
    meta = ddi_table(root)
    images = root / "images" if (root / "images").is_dir() else root
    paths = [images / f for f in meta["DDI_file"]]
    if absent := [p.name for p in paths if not p.is_file()]:
        raise FileNotFoundError(f"{len(absent)} images DDI absentes")
    keys = [f"ddi/{f}" for f in meta["DDI_file"]]
    return items_for(keys, paths, keys), list(meta["tone"])


def isic_items(root: Path, n: int = N_ISIC) -> list[Item]:
    paths = sorted(root.rglob("ISIC_*.jpg"))
    if len(paths) < n:
        raise FileNotFoundError(f"{len(paths)} images ISIC 2019 test, {n} demandées")
    chosen = sorted(np.random.default_rng(0).choice(len(paths), n, replace=False))
    picked = [paths[i] for i in chosen]
    return items_for([f"isic2019_test/{p.name}" for p in picked], picked, [p.stem for p in picked])


def shares(decided: np.ndarray, groups: list[str], seed: int = SEED) -> dict:
    """Part de chaque décision, IC à 95 % par bootstrap des groupes."""
    out = {"n": len(decided), "groups": len(set(groups))}
    draws = {m: [] for m in MODALITIES}
    for idx in _group_resamples(groups, 1000, seed):
        for m in MODALITIES:
            draws[m].append(float((decided[idx] == m).mean()))
    for m in MODALITIES:
        k = int((decided == m).sum())
        out[m] = {"count": k, "value": k / len(decided), "ci": np.percentile(draws[m], [2.5, 97.5]).tolist()}
    return out


def criterion_met(report: dict) -> bool:
    photos_ok = all(report["sources"][s]["dermoscopy"]["ci"][1] <= MAX_TO_DERMOSCOPY for s in PHOTO_SOURCES)
    return photos_ok and report["control_isic"]["dermoscopy"]["value"] >= MIN_ISIC_RECALL


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan-valide", required=True, help="date de validation du plan par le tuteur")
    parser.add_argument("--pad-root", type=Path, default=Path("data/raw/pad_ufes20"))
    parser.add_argument("--milk-root", type=Path, default=Path("data/raw/milk10k"))
    parser.add_argument("--ddi-root", type=Path, default=Path("data/raw/ddi"))
    parser.add_argument("--isic-test", type=Path, default=Path("data/raw/modality/isic_test"))
    parser.add_argument("--checkpoint", type=Path, default=Path("third_party/dinov2/dinov2_vitb14_timm.pth"))
    parser.add_argument("--head", type=Path, default=Path("heads/modality_router_v2.pt"))
    parser.add_argument("--cache", type=Path, default=Path("embeddings/routeur_photos_peau_dinov2_vitb14.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/routeur_photos_peau.json"))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"{args.out} existe : passage unique, rien n'est écrasé")

    ddi, tones = ddi_items(args.ddi_root)
    sets = {"pad_ufes20": pad_items(args.pad_root), "milk10k_clinical": milk_items(args.milk_root), "ddi": ddi}
    control = isic_items(args.isic_test)
    fingerprint = file_fingerprint(args.checkpoint)
    cache = EmbeddingCache(
        args.cache,
        meta={"checkpoint_sha256": fingerprint, "image_size": DINOV2_IMAGE_SIZE, "transform": SKIN_TRANSFORM},
    )
    backbone = DINOv2Backbone(args.checkpoint)
    head, _ = ModalityHead.load(args.head)

    def decide(items: list[Item]) -> np.ndarray:
        print(f"{items[0].key.split('/')[0]} : {len(items)} images", flush=True)
        return np.array(head.predict(embed(items, backbone, cache)))

    report = {
        "plan": f"docs/plans/routeur_photos_peau.md, validé par le tuteur le {args.plan_valide}",
        "run": run_info(),
        "inputs": input_fingerprints({"head": args.head, "checkpoint": args.checkpoint}),
        "threshold": head.threshold,
        "sources": {},
    }
    decided = {}
    for name, items in sets.items():
        decided[name] = decide(items)
        report["sources"][name] = shares(decided[name], [it.group for it in items])
    tone = np.array(tones)
    report["ddi_by_phototype"] = {
        t: shares(decided["ddi"][tone == t], [it.group for it, x in zip(ddi, tone, strict=True) if x == t])
        for t in TONE_GROUPS.values()
    }
    report["control_isic"] = shares(decide(control), [it.group for it in control])
    report["criterion"] = (
        f"chaque source de photos : borne haute de la part vers la dermoscopie <= {MAX_TO_DERMOSCOPY} ; "
        f"rappel de la dermoscopie ISIC >= {MIN_ISIC_RECALL}"
    )
    report["criterion_met"] = criterion_met(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, r in {**report["sources"], "control_isic": report["control_isic"]}.items():
        print(name, {m: round(r[m]["value"], 3) for m in MODALITIES}, "IC derm", r["dermoscopy"]["ci"])
    print("critère atteint :", report["criterion_met"], f"-> {args.out}")


if __name__ == "__main__":
    main()
