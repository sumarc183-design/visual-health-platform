"""Validation externe de la localisation des lésions sur DDR (plan `docs/plans/localisation_externe.md`).

Deux étapes :

    # 1. tokens de patch des 757 images de DDR, pour RETFound et Green (sans lire les masques)
    python scripts/localisation_externe.py tokens --ddr-root data/raw/ddr
    # 2. analyse, passage unique (masques d'IDRiD et de DDR)
    python scripts/localisation_externe.py analyse --plan-valide 2026-12-01 \
        --ddr-root data/raw/ddr --idrid-root <IDRiD « A. Segmentation »>

Méthode fixée par le plan : régressions logistiques par case apprises sur les 54 images
d'entraînement d'IDRiD (tokens archivés le 6 novembre, masques relus), comme le 6 novembre
(C = 1, standardisation, sans réglage), appliquées telles quelles à DDR. AP par type de
lésion sur la grille 56×56 de la rétine, contre la référence de position (fréquence dans
l'entraînement IDRiD). Images de DDR presque identiques à une image d'IDRiD retirées ;
quasi-doublons fusionnés pour le bootstrap (1 000 tirages, graine 42), écarts appariés.
Critère : exsudats durs, Green, borne basse de l'écart AP Green − position > 0,10.
Refuse de réécrire `results/localisation_externe.json`.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.doublons_inter_bases import cross_pairs  # noqa: E402
from src.data.fundus_preprocess import common_mask, crop_mask, crop_mask_annotation  # noqa: E402
from src.data.idrid_dataset import LESIONS, IDRiDSegmentation, read_annotation  # noqa: E402
from src.eval.duplicates import NEAR_DUPLICATE_COSINE, independent_groups  # noqa: E402
from src.eval.provenance import input_fingerprints, run_info  # noqa: E402
from src.explainability.localization import MODELS, FrozenClassifier, cell_targets  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/localisation_externe.md"
PROPOSED = date(2026, 12, 1)
SIZE, EVAL_GRID = 224, 56  # comme scripts/localization_analysis.py
SEED, N_BOOT = 42, 1000
CRITERION_GAP = 0.10
FILES = {"RETFound": "retfound", "RETFound-Green": "green"}
CHECKPOINTS = {
    "RETFound": Path("third_party/retfound/checkpoints/RETFound_mae_natureCFP.pth"),
    "RETFound-Green": Path("third_party/retfound_green/retfoundgreen_statedict.pth"),
}
IDRID_ARCHIVE = Path("results/localization")
DDR_TOKENS = Path("embeddings")
RESULT = Path("results/localisation_externe.json")
DDR_SPLITS = {"train": "label", "valid": "segmentation label", "test": "label"}


def ddr_items(root: Path) -> list[tuple[str, Path, dict[str, Path]]]:
    """(identifiant, image, masque par lésion) pour les trois parties de DDR."""
    items = []
    for split, label_dir in DDR_SPLITS.items():
        base = root / "lesion_segmentation" / split
        for image in sorted((base / "image").glob("*.jpg")):
            masks = {lesion: base / label_dir / lesion / f"{image.stem}.tif" for lesion in LESIONS}
            if missing := [str(p) for p in masks.values() if not p.is_file()]:
                raise FileNotFoundError(f"masques DDR absents : {missing[:2]}")
            items.append((f"ddr/{split}/{image.stem}", image, masks))
    return items


def archived(name: str) -> dict:
    z = np.load(IDRID_ARCHIVE / f"localization_{FILES[name]}.npz", allow_pickle=False)
    manifest = json.loads(str(z["manifest"]))
    if manifest["checkpoint_sha256"] != file_fingerprint(CHECKPOINTS[name]):
        raise ValueError(f"{name} : checkpoint différent de celui des tokens IDRiD archivés")
    return {"ids": [str(i) for i in z["ids"]], "splits": z["splits"], "tokens": z["tokens"], "manifest": manifest}


def step_tokens(root: Path) -> None:
    items = ddr_items(root)
    heads = np.load(IDRID_ARCHIVE / "dr_heads.npz")
    for name, file in FILES.items():
        out = DDR_TOKENS / f"ddr_localisation_{file}.npz"
        if out.exists():
            print(f"{out} existe déjà")
            continue
        archive = archived(name)
        if file_fingerprint(IDRID_ARCHIVE / "dr_heads.npz") != archive["manifest"]["dr_heads_sha256"]:
            raise ValueError("têtes de rétinopathie différentes de celles de l'archive IDRiD")
        model = FrozenClassifier(
            name, CHECKPOINTS[name], heads[f"{file}_weight"], float(heads[f"{file}_bias"]), trust=True
        )
        size = MODELS[name]["image_size"]
        tokens, t0 = [], time.time()
        for k, (_, image_path, _) in enumerate(items):
            with Image.open(image_path) as image:
                array = crop_mask(image.convert("RGB"), size)
            x = torch.from_numpy(array.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
            tokens.append(model.tokens(x)[0].numpy().astype(np.float32))
            if (k + 1) % 50 == 0:
                print(f"{name} {k + 1}/{len(items)} en {time.time() - t0:.0f} s", flush=True)
        np.savez(
            out,
            ids=np.array([i for i, _, _ in items]),
            tokens=np.stack(tokens),
            manifest=np.array(
                json.dumps(
                    {
                        "model": name,
                        "checkpoint_sha256": file_fingerprint(CHECKPOINTS[name]),
                        "image_size": size,
                        "preprocess": "crop-mask",
                        "run": run_info(),
                    }
                )
            ),
        )


def ddr_masks(items) -> list[dict[str, np.ndarray]]:
    out = []
    for _, image_path, paths in items:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            out.append({lesion: crop_mask_annotation(image, read_annotation(p), SIZE) for lesion, p in paths.items()})
    return out


def upsample(grid_values: np.ndarray) -> np.ndarray:
    return np.kron(grid_values, np.ones((EVAL_GRID // len(grid_values),) * 2))


def fit_cells(tokens: np.ndarray, targets: list[np.ndarray], retina: np.ndarray):
    """Régression logistique par case (C = 1, standardisation), comme le 6 novembre."""
    grid = int(np.sqrt(tokens.shape[1]))
    cells = [cell_targets(t, grid, retina) for t in targets]
    inside = cells[0][1].ravel()
    X = tokens[:, inside].reshape(-1, tokens.shape[-1])
    y = np.concatenate([c[0].ravel()[inside] for c in cells])
    scaler = StandardScaler().fit(X)
    return scaler, LogisticRegression(C=1.0, max_iter=1000).fit(scaler.transform(X), y), grid


def predict_cells(model, tokens: np.ndarray) -> np.ndarray:
    scaler, clf, grid = model
    out = []
    for image_tokens in tokens:
        probs = clf.predict_proba(scaler.transform(image_tokens))[:, 1]
        out.append(upsample(probs.reshape(grid, grid)))
    return np.stack(out)


def group_ap(y: np.ndarray, scores: dict[str, np.ndarray], groups: list[str], pairs: list[tuple[str, str]]) -> dict:
    """AP de chaque score et écarts appariés (a − b), bootstrap par groupe."""
    rng = np.random.default_rng(SEED)
    labels = np.asarray(groups)
    ids = np.unique(labels)
    rows = {g: np.flatnonzero(labels == g) for g in ids}

    def ap(idx, s):
        return average_precision_score(y[idx].ravel(), scores[s][idx].ravel())

    full = np.arange(len(y))
    out = {s: {"value": float(ap(full, s))} for s in scores}
    for a, b in pairs:
        out[f"{a}_minus_{b}"] = {"value": out[a]["value"] - out[b]["value"]}
    draws = {k: [] for k in out}
    for _ in range(N_BOOT):
        idx = np.concatenate([rows[g] for g in rng.choice(ids, len(ids), replace=True)])
        if y[idx].sum() == 0:
            continue
        values = {s: ap(idx, s) for s in scores}
        for s in scores:
            draws[s].append(values[s])
        for a, b in pairs:
            draws[f"{a}_minus_{b}"].append(values[a] - values[b])
    for k, d in draws.items():
        out[k]["ci"] = [float(x) for x in np.percentile(d, [2.5, 97.5])]
    out["draws"] = len(draws[next(iter(scores))])
    return out


def analyse(ddr_root: Path, idrid_root: Path) -> dict:
    retina = common_mask(SIZE)
    items = ddr_items(ddr_root)
    archives = {name: archived(name) for name in FILES}
    ddr_tok = {}
    for name, file in FILES.items():
        z = np.load(DDR_TOKENS / f"ddr_localisation_{file}.npz", allow_pickle=False)
        if [str(i) for i in z["ids"]] != [i for i, _, _ in items]:
            raise ValueError(f"{name} : tokens DDR non alignés sur les images")
        ddr_tok[name] = z["tokens"]
    idrid = archives["RETFound-Green"]
    train = np.flatnonzero(idrid["splits"] == "train")
    seg = IDRiDSegmentation(idrid_root, split="train", image_size=SIZE)
    by_id = {seg.ids[i]: seg.masks(i) for i in range(len(seg))}
    train_ids = [idrid["ids"][i] for i in train]
    if missing := [i for i in train_ids if i not in by_id]:
        raise FileNotFoundError(f"masques IDRiD absents : {missing[:3]}")

    # Images DDR presque identiques à une image d'IDRiD : retirées (représentation = moyenne des tokens Green).
    emb_ddr = ddr_tok["RETFound-Green"].mean(axis=1)
    emb_idrid = idrid["tokens"].mean(axis=1)
    linked = sorted({i for i, _ in cross_pairs(emb_ddr, emb_idrid, NEAR_DUPLICATE_COSINE)})
    keep = np.setdiff1d(np.arange(len(items)), linked)
    groups, ddr_pairs = independent_groups(emb_ddr[keep], [items[i][0] for i in keep])
    masks = ddr_masks([items[i] for i in keep])

    report = {"ddr_images": len(items), "removed_linked_to_idrid": len(linked), "near_duplicate_pairs": ddr_pairs}
    report["lesions"] = {}
    for lesion in LESIONS:
        targets_tr = [by_id[i][lesion] for i in train_ids]
        eval_tr = np.stack([cell_targets(t, EVAL_GRID, retina)[0] for t in targets_tr])
        y_all, inside = zip(*[cell_targets(m[lesion], EVAL_GRID, retina) for m in masks], strict=True)
        inside = inside[0]
        y = np.stack(y_all)[:, inside]
        prior = eval_tr.mean(axis=0)[inside]
        scores = {"position": np.repeat(prior[None], len(y), axis=0)}
        for name in FILES:
            model = fit_cells(archives[name]["tokens"][train], targets_tr, retina)
            scores[name] = predict_cells(model, ddr_tok[name][keep])[:, inside]
        report["lesions"][lesion] = {
            "images_with_lesion": int((y.sum(axis=1) > 0).sum()),
            "positive_cells": int(y.sum()),
            **group_ap(
                y,
                scores,
                groups,
                [("RETFound-Green", "position"), ("RETFound", "position"), ("RETFound-Green", "RETFound")],
            ),
        }
    gap = report["lesions"]["EX"]["RETFound-Green_minus_position"]
    report["criterion"] = f"exsudats durs, Green : borne basse de l'écart AP Green − position > {CRITERION_GAP}"
    report["criterion_met"] = bool(gap["ci"][0] > CRITERION_GAP)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["tokens", "analyse"])
    parser.add_argument("--ddr-root", type=Path, required=True)
    parser.add_argument("--idrid-root", type=Path)
    parser.add_argument("--plan-valide")
    args = parser.parse_args()
    if args.step == "tokens":
        step_tokens(args.ddr_root)
        return
    if not args.plan_valide or date.fromisoformat(args.plan_valide) < PROPOSED or not args.idrid_root:
        raise SystemExit("--plan-valide (>= 2026-12-01) et --idrid-root sont exigés")
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")
    report = analyse(args.ddr_root, args.idrid_root)
    report = {
        "plan": f"{PLAN}, validé par le tuteur le {args.plan_valide}",
        "run": run_info(),
        "inputs": input_fingerprints(
            {f"ddr_tokens_{f}": DDR_TOKENS / f"ddr_localisation_{f}.npz" for f in FILES.values()}
            | {f"idrid_tokens_{f}": IDRID_ARCHIVE / f"localization_{f}.npz" for f in FILES.values()}
        ),
        **report,
    }
    RESULT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("run", "inputs")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
