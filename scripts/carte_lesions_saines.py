"""Seconde carte de `--explain` sur des images sans rétinopathie (Messidor-2).

Plan : docs/plans/carte_lesions_images_saines.md (analyse courte, règle du 9 décembre 2026 :
plan et script commités avant tout calcul).

    # 1. probabilités de la carte servie, case par case (ne lit pas les grades ; reprend là où
    #    elle s'est arrêtée)
    python scripts/carte_lesions_saines.py cartes --messidor-root data/raw/messidor2
    # 2. passage unique : AUROC du score « 5 % en cyan », grade >= 2 contre grade 0
    python scripts/carte_lesions_saines.py analyse --messidor-root data/raw/messidor2

Chaîne servie sans changement : `Predictor.patch_tokens` (RETFound-Green, 392 px, crop-mask)
puis `LesionCells` (heads/lesions_green_cells.pt).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cartes_explain import IDRID_ARCHIVE  # noqa: E402
from scripts.confirmation_external import messidor_table  # noqa: E402
from scripts.doublons_inter_bases import cross_pairs  # noqa: E402
from scripts.occlusion_externe import MODELS, images_digest  # noqa: E402
from src.eval.duplicates import NEAR_DUPLICATE_COSINE  # noqa: E402
from src.eval.metrics import auroc_ci  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.explainability.lesion_cells import LESION_MODEL_V1, LesionCells  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/carte_lesions_images_saines.md"
CACHE = Path("embeddings/messidor2_lesion_cells.npz")
RESULT = Path("results/carte_lesions_saines.json")
NAME = "RETFound-Green"
SEED = 42
TOP = 0.05  # part de la planche mise en cyan (lesion_overlay)
FLOOR = 0.5  # seuil descriptif


def retina_cells(image: torch.Tensor, grid: int) -> np.ndarray:
    """Image préparée (3, S, S) -> cases (grid, grid) au moins à moitié dans la rétine."""
    retina = (image.amax(dim=0) > 0).numpy().astype(np.float32)
    step = retina.shape[0] // grid
    if step * grid != retina.shape[0]:
        raise ValueError(f"grille {grid} incompatible avec {retina.shape[0]} pixels")
    return retina.reshape(grid, step, grid, step).mean(axis=(1, 3)) >= 0.5


def image_scores(probabilities: np.ndarray, inside: np.ndarray) -> dict[str, float]:
    """Score « 5 % en cyan » et descriptifs, sur les cases de rétine seulement."""
    p = np.sort(probabilities[inside])[::-1]
    if len(p) == 0:
        raise ValueError("aucune case de rétine")
    k = max(1, int(np.ceil(TOP * len(p))))
    return {"top5_mean": float(p[:k].mean()), "max": float(p[0]), "share_ge_floor": float((p >= FLOOR).mean())}


def step_maps(root: Path, save_every: int = 50) -> None:
    from src.pipeline.inference import Predictor

    table = messidor_table(root)  # seuls les chemins servent ici
    ids, paths = list(table["key"]), list(table["path"])
    lesions = LesionCells(LESION_MODEL_V1)
    head, checkpoint = MODELS[NAME]
    predictor = Predictor(head, checkpoint, device="cpu")
    if (reason := lesions.incompatibility(predictor.provenance)) is not None:
        raise ValueError(reason)
    done = {"ids": [], "probabilities": [], "inside": [], "mean_tokens": []}
    if CACHE.exists():
        with np.load(CACHE, allow_pickle=False) as z:
            done = {k: [str(i) for i in z[k]] if k == "ids" else list(z[k]) for k in done}
        if done["ids"] != ids[: len(done["ids"])]:
            raise ValueError(f"{CACHE} : non aligné sur les images de Messidor-2")
    manifest = {
        "images_sha256": images_digest(list(zip(ids, paths, strict=True))),
        "lesion_model_sha256": file_fingerprint(LESION_MODEL_V1),
        "checkpoint_sha256": file_fingerprint(checkpoint),
    }
    t0 = time.time()
    for k in range(len(done["ids"]), len(ids)):
        with torch.no_grad():
            tokens, prepared = predictor.patch_tokens(paths[k])
        done["ids"].append(ids[k])
        done["probabilities"].append(lesions.probabilities(tokens).astype(np.float32))
        done["inside"].append(retina_cells(prepared.cpu(), lesions.grid))
        done["mean_tokens"].append(tokens.mean(axis=0).astype(np.float32))
        if (k + 1) % save_every == 0 or k + 1 == len(ids):
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                CACHE,
                ids=np.array(done["ids"]),
                probabilities=np.stack(done["probabilities"]),
                inside=np.stack(done["inside"]),
                mean_tokens=np.stack(done["mean_tokens"]),
                manifest=np.array(json.dumps({**manifest, "run": run_info()})),
            )
            print(f"{k + 1}/{len(ids)} en {time.time() - t0:.0f} s", flush=True)


def summary(values: np.ndarray) -> dict[str, float]:
    q = np.percentile(values, [5, 25, 50, 75, 95])
    return {"n": int(len(values)), **{f"q{p}": float(v) for p, v in zip((5, 25, 50, 75, 95), q, strict=True)}}


def compare_grades(scores: dict[str, np.ndarray], grade: np.ndarray, groups: np.ndarray, positive) -> dict:
    keep = (grade == 0) | positive
    y = positive[keep].astype(int)
    return {
        key: {
            **auroc_ci(y, scores[key][keep], list(groups[keep]), seed=SEED),
            "n_pos": int(y.sum()),
            "n_neg": int((1 - y).sum()),
        }
        for key in ("top5_mean", "max", "share_ge_floor")
    }


def step_analysis(root: Path) -> None:
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")
    table = messidor_table(root)
    with np.load(CACHE, allow_pickle=False) as z:
        manifest = json.loads(str(z["manifest"]))
        if [str(i) for i in z["ids"]] != list(table["key"]):
            raise ValueError("cartes Messidor-2 incomplètes ou non alignées")
        probabilities, inside, mean_tokens = z["probabilities"], z["inside"], z["mean_tokens"]
    if manifest["images_sha256"] != images_digest(list(zip(table["key"], table["path"], strict=True))):
        raise ValueError("cartes calculées sur d'autres images de Messidor-2")
    if manifest["lesion_model_sha256"] != file_fingerprint(LESION_MODEL_V1):
        raise ValueError("carte de lésions différente de celle servie")
    with np.load(IDRID_ARCHIVE, allow_pickle=False) as z:
        idrid_mean = z["tokens"].mean(axis=1)
    removed = sorted({i for i, _ in cross_pairs(mean_tokens, idrid_mean, NEAR_DUPLICATE_COSINE)})
    keep = np.setdiff1d(np.arange(len(table)), removed)
    rows = [image_scores(probabilities[i], inside[i]) for i in keep]
    scores = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    grade = table["grade"].to_numpy()[keep]
    groups = table["group"].to_numpy()[keep]
    principal = compare_grades(scores, grade, groups, grade >= 2)
    report = {
        "plan": f"{PLAN} (analyse courte, plan et script commités avant calcul ; règle du 9 décembre 2026)",
        "run": run_info(),
        "maps": manifest,
        "images": len(table),
        "removed_near_duplicates_of_idrid": [str(table["key"].iloc[i]) for i in removed],
        "images_analysed": int(len(keep)),
        "principal_grade_ge2_vs_0": principal,
        "descriptive_grade1_vs_0": compare_grades(scores, grade, groups, grade == 1),
        "score_by_grade": {str(g): summary(scores["top5_mean"][grade == g]) for g in sorted(set(grade))},
        "grade0_images_with_a_cell_ge_floor": float((scores["max"][grade == 0] >= FLOOR).mean()),
        "criterion": "principal : borne basse de l'AUROC (top5_mean, grade >= 2 contre 0) >= 0,80",
    }
    report["criterion_met"] = bool(principal["top5_mean"]["ci"][0] >= 0.80)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shown = ("images_analysed", "principal_grade_ge2_vs_0", "criterion_met")
    print(json.dumps({k: report[k] for k in shown}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["cartes", "analyse"])
    parser.add_argument("--messidor-root", type=Path, default=Path("data/raw/messidor2"))
    args = parser.parse_args()
    if args.step == "cartes":
        step_maps(args.messidor_root)
    else:
        step_analysis(args.messidor_root)


if __name__ == "__main__":
    main()
