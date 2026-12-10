"""Seconde carte de `--explain`, version 2 : apprise aussi sur des rétines saines.

Plan : docs/plans/carte_lesions_v2.md (validé par le tuteur le 9 décembre 2026, avant tout calcul).

    # 1. tokens des images de grading d'apprentissage d'IDRiD (grade 0 et grade >= 2)
    python scripts/carte_lesions_v2.py tokens
    # 2. choix de la variante, du plancher, et carte v2 (IDRiD seulement ; jamais réécrit)
    python scripts/carte_lesions_v2.py selection
    # 3. passage unique : détection sur DeepDRiD, non-régression de la localisation sur TJDR
    python scripts/carte_lesions_v2.py test

Même méthode que la v1 (régression logistique par case, C = 1, standardisation, cases de la
rétine commune) ; les images saines entrent avec une cible vide.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.carte_lesions_saines import retina_cells  # noqa: E402
from scripts.cartes_explain import idrid_base  # noqa: E402
from scripts.cartes_explain_tjdr import CACHE as TJDR_CACHE  # noqa: E402
from scripts.cartes_explain_tjdr import tjdr_items, tjdr_masks  # noqa: E402
from scripts.confirmation_deepdrid import deepdrid_table  # noqa: E402
from scripts.doublons_inter_bases import cross_pairs  # noqa: E402
from scripts.localisation_externe import upsample  # noqa: E402
from scripts.localization_analysis import SIZE, lesion_target, mean_ci, occlusion_scores  # noqa: E402
from scripts.occlusion_externe import images_digest  # noqa: E402
from src.data.fundus_preprocess import common_mask  # noqa: E402
from src.eval.duplicates import NEAR_DUPLICATE_COSINE  # noqa: E402
from src.eval.metrics import auroc_ci  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.explainability.lesion_cells import LESION_MODEL_V1, LesionCells, save_lesion_model  # noqa: E402
from src.explainability.localization import MODELS, cell_targets, resize_map  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.registry import REGISTRY  # noqa: E402

PLAN = "docs/plans/carte_lesions_v2.md"
IDRID_SEG = Path("data/raw/idrid_segmentation")
IDRID_GRADING = Path("data/raw/idrid_grading/B. Disease Grading")
DEEPDRID = Path("data/raw/deepdrid/regular_fundus_images")
GRADING_CACHE = Path("embeddings/idrid_grading_train_tokens_green.npz")
DEEPDRID_CACHE = Path("embeddings/deepdrid_lesion_cells_v2.npz")
V2_MODEL = Path("heads/lesions_green_cells_v2.pt")
SELECTION = Path("results/carte_lesions_v2_selection.json")
RESULT = Path("results/carte_lesions_v2_test.json")
SEED = 42
FOLDS = 5
VARIANTS = [(0, "1"), (50, "1"), (50, "equilibre"), (134, "equilibre"), (134, "1")]
FLOOR_QUANTILE = 95
MAX_PIXEL_LOSS = 0.02


# --- méthode ------------------------------------------------------------------------------


def fit_weighted(lesion_tokens, lesion_masks, healthy_tokens, weight: str):
    """Régression par case : images malades (cible = union des lésions) + saines (cible vide)."""
    retina = common_mask(SIZE)
    grid = int(np.sqrt(lesion_tokens.shape[1]))
    cells = [cell_targets(lesion_target(m, "lesions"), grid, retina) for m in lesion_masks]
    inside = cells[0][1].ravel()
    X = [lesion_tokens[:, inside].reshape(-1, lesion_tokens.shape[-1])]
    y = [np.concatenate([c[0].ravel()[inside] for c in cells])]
    w = [np.ones(len(y[0]))]
    if len(healthy_tokens):
        h = healthy_tokens[:, inside].reshape(-1, healthy_tokens.shape[-1]).astype(np.float32)
        X.append(h)
        y.append(np.zeros(len(h), bool))
        scale = len(lesion_tokens) / len(healthy_tokens) if weight == "equilibre" else 1.0
        w.append(np.full(len(h), scale))
    X, y, w = np.concatenate(X).astype(np.float32), np.concatenate(y), np.concatenate(w)
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(scaler.transform(X), y, sample_weight=w)
    return scaler, clf, grid


def cell_probabilities(model, tokens: np.ndarray) -> np.ndarray:
    """Tokens (n, grid², D) -> probabilités (n, grid, grid)."""
    scaler, clf, grid = model
    flat = tokens.reshape(-1, tokens.shape[-1]).astype(np.float32)
    return clf.predict_proba(scaler.transform(flat))[:, 1].reshape(len(tokens), grid, grid)


def image_score(probabilities: np.ndarray, inside: np.ndarray) -> float:
    """Score de l'image fixé par le plan : probabilité maximale des cases de rétine."""
    return float(probabilities[inside].max())


def pixel_aurocs(probabilities: np.ndarray, masks: list[dict]) -> np.ndarray:
    """AUROC au pixel de chaque image (union des lésions), comme le plan du 4 décembre."""
    maps = np.stack([resize_map(upsample(p), SIZE) for p in probabilities])
    return occlusion_scores(maps, masks, "lesions", common_mask(SIZE))["own"]


# --- étape 1 : tokens ---------------------------------------------------------------------


def grading_items() -> pd.DataFrame:
    labels = pd.read_csv(IDRID_GRADING / "2. Groundtruths" / "a. IDRiD_Disease Grading_Training Labels.csv")
    labels = labels.rename(columns=lambda c: c.strip())[["Image name", "Retinopathy grade"]].dropna()
    labels = labels[(labels["Retinopathy grade"] == 0) | (labels["Retinopathy grade"] >= 2)].reset_index(drop=True)
    folder = IDRID_GRADING / "1. Original Images" / "a. Training Set"
    labels["path"] = [folder / f"{name}.jpg" for name in labels["Image name"]]
    missing = [str(p) for p in labels["path"] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images IDRiD absentes, ex. {missing[:3]}")
    return labels


def served_predictor():
    from src.pipeline.inference import Predictor

    preset = REGISTRY["dr_screening"].preset()
    predictor = Predictor(preset["head"], preset["checkpoint"], preset["thresholds"], policy=preset["policy"])
    if (reason := LesionCells(LESION_MODEL_V1).incompatibility(predictor.provenance)) is not None:
        raise ValueError(reason)
    return predictor


def step_tokens() -> None:
    if GRADING_CACHE.exists():
        raise SystemExit(f"{GRADING_CACHE} existe déjà")
    items = grading_items()
    predictor = served_predictor()
    tokens, inside = [], []
    t0 = time.time()
    for k, path in enumerate(items["path"]):
        with torch.no_grad():
            t, prepared = predictor.patch_tokens(path)
        tokens.append(t.astype(np.float16))
        inside.append(retina_cells(prepared.cpu(), int(np.sqrt(len(t)))))
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(items)} en {time.time() - t0:.0f} s", flush=True)
    GRADING_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        GRADING_CACHE,
        ids=np.array(items["Image name"].astype(str).tolist()),
        grades=items["Retinopathy grade"].to_numpy(),
        tokens=np.stack(tokens),
        inside=np.stack(inside),
        manifest=np.array(
            json.dumps({"run": run_info(), "checkpoint_sha256": predictor.provenance["checkpoint_sha256"]})
        ),
    )


# --- étape 2 : choix sur IDRiD ------------------------------------------------------------


def evaluate_variant(n_healthy, weight, fit, healthy_tokens, healthy_inside, pos_tokens, pos_inside) -> dict:
    """Validation croisée : AUROC au pixel (malades retenues), AUROC image (saines retenues
    contre grade >= 2, score moyen des 5 modèles), scores des saines retenues."""
    rng = np.random.default_rng(SEED)
    lesion_folds = list(KFold(FOLDS, shuffle=True, random_state=SEED).split(fit["tokens"]))
    healthy_folds = list(KFold(FOLDS, shuffle=True, random_state=SEED).split(healthy_tokens))
    pixel = np.full(len(fit["tokens"]), np.nan)
    healthy_scores = np.full(len(healthy_tokens), np.nan)
    pos_scores = np.zeros(len(pos_tokens))
    for (l_train, l_test), (h_train, h_test) in zip(lesion_folds, healthy_folds, strict=True):
        chosen = rng.permutation(h_train)[: min(n_healthy, len(h_train))]
        model = fit_weighted(fit["tokens"][l_train], [fit["masks"][i] for i in l_train], healthy_tokens[chosen], weight)
        pixel[l_test] = pixel_aurocs(
            cell_probabilities(model, fit["tokens"][l_test]), [fit["masks"][i] for i in l_test]
        )
        probs = cell_probabilities(model, healthy_tokens[h_test])
        healthy_scores[h_test] = [image_score(p, m) for p, m in zip(probs, healthy_inside[h_test], strict=True)]
        probs = cell_probabilities(model, pos_tokens)
        pos_scores += np.array([image_score(p, m) for p, m in zip(probs, pos_inside, strict=True)]) / FOLDS
    y = np.r_[np.zeros(len(healthy_scores)), np.ones(len(pos_scores))]
    scores = np.r_[healthy_scores, pos_scores]
    keys = [f"img{i}" for i in range(len(y))]
    return {
        "n_healthy": n_healthy,
        "weight": weight,
        "pixel_auroc": mean_ci(pixel, np.random.default_rng(SEED)),
        "image_auroc": auroc_ci(y.astype(int), scores, keys, seed=SEED),
        "healthy_scores": healthy_scores.tolist(),
    }


def step_selection() -> None:
    if SELECTION.exists() or V2_MODEL.exists():
        raise SystemExit("sélection déjà faite : rien n'est réécrit")
    fit, idrid = idrid_base(IDRID_SEG)
    with np.load(GRADING_CACHE, allow_pickle=False) as z:
        ids, grades = [str(i) for i in z["ids"]], z["grades"]
        tokens, inside = z["tokens"], z["inside"]
        manifest = json.loads(str(z["manifest"]))
    if manifest["checkpoint_sha256"] != idrid["manifest"]["checkpoint_sha256"]:
        raise ValueError("tokens du grading d'un autre checkpoint que ceux de la segmentation")
    seg_mean = np.concatenate([fit["tokens"], idrid["tokens"]]).mean(axis=1)
    linked = sorted(
        {i for i, _ in cross_pairs(tokens.astype(np.float32).mean(axis=1), seg_mean, NEAR_DUPLICATE_COSINE)}
    )
    keep = np.setdiff1d(np.arange(len(ids)), linked)
    healthy = keep[grades[keep] == 0]
    positive = keep[grades[keep] >= 2]
    variants = [
        evaluate_variant(n, w, fit, tokens[healthy], inside[healthy], tokens[positive], inside[positive])
        for n, w in VARIANTS
    ]
    v1_pixel = variants[0]["pixel_auroc"]["mean"]
    eligible = [v for v in variants if v["pixel_auroc"]["mean"] >= v1_pixel - MAX_PIXEL_LOSS]
    chosen = max(eligible, key=lambda v: v["image_auroc"]["ci"][0])
    floor = float(np.percentile(chosen["healthy_scores"], FLOOR_QUANTILE))
    rng = np.random.default_rng(SEED)
    train_healthy = rng.permutation(healthy)[: min(chosen["n_healthy"], len(healthy))]
    model = fit_weighted(fit["tokens"], fit["masks"], tokens[train_healthy], chosen["weight"])
    scaler, clf, grid = model
    provenance = {
        "checkpoint_sha256": idrid["manifest"]["checkpoint_sha256"],
        "train": f"IDRiD, 54 images de segmentation + {len(train_healthy)} images de grade 0 (grading), CC BY 4.0",
        "target": "union des lésions MA, HE, EX, SE ; images saines : cible vide",
        "weight": chosen["weight"],
        "floor": floor,
        "plan": f"{PLAN} (validé le 2026-12-09)",
        "sklearn": sklearn.__version__,
    }
    save_lesion_model(V2_MODEL, scaler, clf, grid, MODELS["RETFound-Green"]["image_size"], provenance)
    report = {
        "plan": f"{PLAN} (validé par le tuteur le 2026-12-09)",
        "run": run_info(),
        "removed_near_duplicates_of_segmentation": [ids[i] for i in linked],
        "healthy_images": int(len(healthy)),
        "positive_images_grade_ge2": int(len(positive)),
        "variants": [{k: v for k, v in var.items() if k != "healthy_scores"} for var in variants],
        "chosen": {"n_healthy": chosen["n_healthy"], "weight": chosen["weight"]},
        "floor": floor,
        "train_healthy_ids": [ids[i] for i in train_healthy],
        "v2_model": str(V2_MODEL),
        "v2_model_sha256": file_fingerprint(V2_MODEL),
    }
    SELECTION.parent.mkdir(parents=True, exist_ok=True)
    SELECTION.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("chosen", "floor", "v2_model_sha256")}, indent=2))


# --- étape 3 : test unique ----------------------------------------------------------------


def step_deepdrid_maps(v1: LesionCells, v2: LesionCells, save_every: int = 50) -> dict:
    """Scores v1 et v2, cases au-dessus du plancher et signal de la tête, image par image."""
    table = deepdrid_table(DEEPDRID)
    ids, paths = list(table["key"]), [Path(p) for p in table["path"]]
    done = {"ids": [], "v1": [], "v2": [], "v2_cells_ge_floor": [], "head_positive": []}
    if DEEPDRID_CACHE.exists():
        with np.load(DEEPDRID_CACHE, allow_pickle=False) as z:
            done = {k: [str(i) for i in z[k]] if k == "ids" else list(z[k]) for k in done}
        if done["ids"] != ids[: len(done["ids"])]:
            raise ValueError(f"{DEEPDRID_CACHE} : non aligné sur DeepDRiD")
    predictor = served_predictor()
    floor = float(torch.load(V2_MODEL, map_location="cpu", weights_only=True)["floor"])
    t0 = time.time()
    for k in range(len(done["ids"]), len(ids)):
        with torch.no_grad():
            tokens, prepared = predictor.patch_tokens(paths[k])
        inside = retina_cells(prepared.cpu(), v1.grid)
        p2 = v2.probabilities(tokens)
        findings = predictor.predict(paths[k]).findings
        done["ids"].append(ids[k])
        done["v1"].append(image_score(v1.probabilities(tokens), inside))
        done["v2"].append(image_score(p2, inside))
        done["v2_cells_ge_floor"].append(int((p2[inside] >= floor).sum()))
        done["head_positive"].append(bool(any(f["decision"] for f in findings.values())))
        if (k + 1) % save_every == 0 or k + 1 == len(ids):
            DEEPDRID_CACHE.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                DEEPDRID_CACHE,
                **{key: np.array(v) for key, v in done.items()},
                manifest=np.array(json.dumps({"images_sha256": images_digest(list(zip(ids, paths, strict=True)))})),
            )
            print(f"{k + 1}/{len(ids)} en {time.time() - t0:.0f} s", flush=True)
    return {"table": table, "floor": floor, **{k: np.array(v) for k, v in done.items()}}


def step_test() -> None:
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    if file_fingerprint(V2_MODEL) != selection["v2_model_sha256"]:
        raise ValueError("carte v2 différente de celle figée à la sélection")
    v1, v2 = LesionCells(LESION_MODEL_V1), LesionCells(V2_MODEL)
    d = step_deepdrid_maps(v1, v2)
    grade, groups = d["table"]["grade"].to_numpy(), d["table"]["group"].to_numpy()
    detection = {}
    for name, positive in (("grade_ge2_vs_0", grade >= 2), ("grade1_vs_0", grade == 1)):
        keep = (grade == 0) | positive
        y = positive[keep].astype(int)
        detection[name] = {
            m: {
                **auroc_ci(y, d[m][keep], list(groups[keep]), seed=SEED),
                "n_pos": int(y.sum()),
                "n_neg": int((1 - y).sum()),
            }
            for m in ("v1", "v2")
        }
    coloured = d["v2_cells_ge_floor"] > 0
    shown = coloured & d["head_positive"]
    display = {}
    for g, mask in (("grade0", grade == 0), ("grade1", grade == 1), ("grade_ge2", grade >= 2)):
        display[g] = {
            "images": int(mask.sum()),
            "share_with_coloured_cells_floor_only": float(coloured[mask].mean()),
            "share_with_coloured_cells_floor_and_head": float(shown[mask].mean()),
        }
    # non-régression de la localisation sur TJDR (images et cache du 4 décembre)
    items = tjdr_items(Path("data/raw/tjdr"))
    with np.load(TJDR_CACHE, allow_pickle=False) as z:
        if [str(i) for i in z["ids"]] != [i for i, _, _ in items]:
            raise ValueError("cache TJDR non aligné")
        tjdr_tokens = z["tokens"]
    masks = tjdr_masks(items)
    a1 = pixel_aurocs(np.stack([v1.probabilities(t) for t in tjdr_tokens]), masks)
    a2 = pixel_aurocs(np.stack([v2.probabilities(t) for t in tjdr_tokens]), masks)
    rng = np.random.default_rng(SEED)
    localisation = {"v1": mean_ci(a1, rng), "v2": mean_ci(a2, rng), "v2_minus_v1": mean_ci(a2 - a1, rng)}
    report = {
        "plan": f"{PLAN} (validé par le tuteur le 2026-12-09)",
        "run": run_info(),
        "selection": selection["chosen"],
        "floor": d["floor"],
        "v2_model_sha256": selection["v2_model_sha256"],
        "deepdrid_images": int(len(grade)),
        "detection_deepdrid": detection,
        "display_deepdrid": display,
        "localisation_tjdr": localisation,
    }
    report["criterion_1_met"] = bool(detection["grade_ge2_vs_0"]["v2"]["ci"][0] >= 0.80)
    report["criterion_2_met"] = bool(localisation["v2_minus_v1"]["ci"][0] >= -MAX_PIXEL_LOSS)
    RESULT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shown_keys = ("detection_deepdrid", "display_deepdrid", "localisation_tjdr", "criterion_1_met", "criterion_2_met")
    print(json.dumps({k: report[k] for k in shown_keys}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["tokens", "selection", "test"])
    args = parser.parse_args()
    {"tokens": step_tokens, "selection": step_selection, "test": step_test}[args.step]()


if __name__ == "__main__":
    main()
