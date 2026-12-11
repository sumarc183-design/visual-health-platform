"""Carte de lésions v1 ou v2 : écart apparié de détection sur FDR26.

Plan : docs/plans/carte_lesions_v1_v2_fdr26.md (validé le 11 décembre 2026, avant tout calcul).

    # 1. plancher de la v1 sur les 134 images saines d'IDRiD, à écrire dans le plan avant le test
    python scripts/carte_lesions_v1_v2_fdr26.py plancher
    # 2. score v1 et v2 de chaque image de FDR26, sans lire les stades (reprend après un arrêt)
    python scripts/carte_lesions_v1_v2_fdr26.py cartes
    # 3. passage unique : écart apparié, critère secondaire, descriptifs
    python scripts/carte_lesions_v1_v2_fdr26.py test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.carte_lesions_v2 import (  # noqa: E402
    FLOOR_QUANTILE,
    GRADING_CACHE,
    SEED,
    SELECTION,
    V2_MODEL,
    image_score,
    retina_cells,
    served_predictor,
)
from scripts.carte_lesions_v2_correction import display_shares, served_identity  # noqa: E402
from scripts.confirmation_fdr26 import fdr26_table  # noqa: E402
from src.eval.metrics import auroc_ci, paired_bootstrap_diff  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.explainability.lesion_cells import LESION_MODEL_V1, LesionCells  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/carte_lesions_v1_v2_fdr26.md"
ROOT = Path("data/raw/fdr26")
SCREENING = Path("results/confirmation_fdr26.npz")
SCREENING_REPORT = Path("results/confirmation_fdr26.json")
CACHE = Path("embeddings/fdr26_lesion_scores_v1_v2.npz")
V1_FLOOR = Path("results/carte_lesions_v1_plancher.json")
RESULT = Path("results/carte_lesions_v1_v2_fdr26.json")
CRITERION_AUROC = 0.80


def load_maps() -> tuple[LesionCells, LesionCells]:
    """Cartes v1 et v2 ; la v2 doit être celle figée à la sélection."""
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    if file_fingerprint(V2_MODEL) != selection["v2_model_sha256"]:
        raise ValueError("carte v2 différente de celle figée à la sélection")
    return LesionCells(LESION_MODEL_V1), LesionCells(V2_MODEL)


def model_fingerprints() -> dict:
    return {"v1_model_sha256": file_fingerprint(LESION_MODEL_V1), "v2_model_sha256": file_fingerprint(V2_MODEL)}


def floor_of(scores) -> float:
    """Même règle que le plancher de la v2 : 95e centile du score des images saines."""
    return float(np.percentile(scores, FLOOR_QUANTILE))


def decision(ci: list[float]) -> str:
    """Conséquence fixée par le plan selon l'IC de l'écart d'AUROC v2 - v1."""
    low, high = ci
    if low > 0:
        return "gain de la v2 confirmé : la v2 reste servie"
    if high < 0:
        return "v1 meilleure en détection : proposer le retour à la v1 avec l'affichage absolu"
    return "pas de différence démontrée : choix à soumettre (garder la v2 ou revenir à la v1)"


def detection(positive: np.ndarray, grade: np.ndarray, v1: np.ndarray, v2: np.ndarray, groups: np.ndarray) -> dict:
    """AUROC de v1 et v2, positifs contre stade 0, et écart apparié v2 - v1 (bootstrap par patient)."""
    keep = positive | (grade == 0)
    y, g = positive[keep].astype(int), list(groups[keep])
    diff = paired_bootstrap_diff(y[:, None], v1[keep][:, None], v2[keep][:, None], ["lesions"], g, seed=SEED)
    return {
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
        "patients": len(set(g)),
        "v1": auroc_ci(y, v1[keep], g, seed=SEED),
        "v2": auroc_ci(y, v2[keep], g, seed=SEED),
        "v2_minus_v1": diff["lesions"],
    }


def step_floor() -> None:
    if V1_FLOOR.exists():
        raise SystemExit(f"{V1_FLOOR} existe déjà : rien n'est réécrit")
    v1, _ = load_maps()
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    with np.load(GRADING_CACHE, allow_pickle=False) as z:
        ids, grades = [str(i) for i in z["ids"]], z["grades"]
        tokens, inside = z["tokens"], z["inside"]
        manifest = json.loads(str(z["manifest"]))
    if manifest["checkpoint_sha256"] != v1.checkpoint_sha256:
        raise ValueError("tokens du grading d'un autre checkpoint que celui de la v1")
    rows = [ids.index(i) for i in selection["train_healthy_ids"]]
    if len(rows) != 134 or not (grades[rows] == 0).all():
        raise ValueError("134 images saines d'IDRiD attendues")
    scores = [image_score(v1.probabilities(tokens[r]), inside[r]) for r in rows]
    report = {
        "plan": PLAN,
        "run": run_info(),
        **model_fingerprints(),
        "images": len(rows),
        "rule": f"{FLOOR_QUANTILE}e centile du score maximum des cases",
        "floor": floor_of(scores),
    }
    V1_FLOOR.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"floor": report["floor"]}))


def step_maps(save_every: int = 50) -> None:
    """Scores image par image ; aucun stade n'est lu ni affiché."""
    table = fdr26_table(ROOT).set_index("key")
    with np.load(SCREENING, allow_pickle=False) as z:
        ids = [str(k) for k in z["keys"]]
    paths = table["path"].loc[ids].tolist()
    v1, v2 = load_maps()
    predictor = served_predictor()
    if (reason := v2.incompatibility(predictor.provenance)) is not None:
        raise ValueError(reason)
    manifest = {**model_fingerprints(), "checkpoint_sha256": predictor.provenance["checkpoint_sha256"]}
    done = {"ids": [], "v1": [], "v2": []}
    if CACHE.exists():
        with np.load(CACHE, allow_pickle=False) as z:
            if json.loads(str(z["manifest"])) != manifest:
                raise ValueError(f"{CACHE} : calculé avec d'autres modèles")
            done = {k: [str(i) for i in z[k]] if k == "ids" else list(z[k]) for k in done}
        if done["ids"] != ids[: len(done["ids"])]:
            raise ValueError(f"{CACHE} : non aligné sur FDR26")
    start, t0 = len(done["ids"]), time.time()
    for k in range(start, len(ids)):
        tokens, prepared = predictor.patch_tokens(paths[k])
        inside = retina_cells(prepared.cpu(), v1.grid)
        done["ids"].append(ids[k])
        done["v1"].append(image_score(v1.probabilities(tokens), inside))
        done["v2"].append(image_score(v2.probabilities(tokens), inside))
        if (k + 1) % save_every == 0 or k + 1 == len(ids):
            tmp = CACHE.with_name(CACHE.stem + ".tmp.npz")
            np.savez(tmp, **{n: np.array(v) for n, v in done.items()}, manifest=np.array(json.dumps(manifest)))
            os.replace(tmp, CACHE)
            print(f"{k + 1}/{len(ids)} en {time.time() - t0:.0f} s", flush=True)


def step_test() -> None:
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")
    _, v2_map = load_maps()
    fingerprints = model_fingerprints()
    floor_report = json.loads(V1_FLOOR.read_text(encoding="utf-8"))
    if any(floor_report[k] != v for k, v in fingerprints.items()):
        raise SystemExit("plancher v1 calculé avec d'autres cartes")
    identity, threshold = served_identity()
    stored = json.loads(SCREENING_REPORT.read_text(encoding="utf-8"))
    same = ("head_sha256", "checkpoint_sha256", "thresholds_fingerprint")
    if any(stored["dr_screening_identity"][k] != identity[k] for k in same):
        raise SystemExit("la tête servie a changé depuis confirmation_fdr26 : recalcul nécessaire")
    if abs(stored["dr_screening_threshold"] - threshold) > 1e-12:
        raise SystemExit("seuil servi différent de celui de confirmation_fdr26")
    with np.load(SCREENING, allow_pickle=False) as z:
        keys, groups, grade = [str(k) for k in z["keys"]], z["groups"], z["grade"]
        p_head = z["p_dr_screening"].astype(np.float64)
    with np.load(CACHE, allow_pickle=False) as z:
        ids, v1, v2, manifest = [str(i) for i in z["ids"]], z["v1"], z["v2"], json.loads(str(z["manifest"]))
    if ids != keys:
        raise SystemExit("scores incomplets ou non alignés sur FDR26")
    if any(manifest[k] != v for k, v in fingerprints.items()):
        raise SystemExit("scores calculés avec d'autres cartes")
    head = p_head >= threshold
    main_result = detection(grade >= 2, grade, v1, v2, groups)
    report = {
        "plan": f"{PLAN} (validé le 2026-12-11)",
        "run": run_info(),
        "inputs": {str(f): file_fingerprint(f) for f in (CACHE, SCREENING, V1_FLOOR)},
        **fingerprints,
        "dr_screening_identity": identity,
        "images": len(ids),
        "patients": len(set(groups.tolist())),
        "grade_ge2_vs_0": main_result,
        "grade1_vs_0": detection(grade == 1, grade, v1, v2, groups),
        "floors": {"v1": floor_report["floor"], "v2": v2_map.floor},
        "display": {
            "v1": display_shares(v1 >= floor_report["floor"], head, grade),
            "v2": display_shares(v2 >= v2_map.floor, head, grade),
        },
        "decision": decision(main_result["v2_minus_v1"]["ci"]),
        "secondary_met": bool(main_result["v2"]["ci"][0] >= CRITERION_AUROC),
    }
    RESULT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shown = ("grade_ge2_vs_0", "grade1_vs_0", "floors", "display", "decision", "secondary_met")
    print(json.dumps({k: report[k] for k in shown}, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["plancher", "cartes", "test"])
    args = parser.parse_args()
    {"plancher": step_floor, "cartes": step_maps, "test": step_test}[args.step]()


if __name__ == "__main__":
    main()
