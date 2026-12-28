"""Comparer les seuils de K1 sur le même lot déjà lu, sans modifier les analyses initiales."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.k1_depistage import decisions, stored_scores
from scripts.k1_paraguay import ANNOTATIONS, read_table
from scripts.k1_paraguay_seuil_local import K1_PARAGUAY, halves
from src.eval.single_run import single_run
from src.models.embedding_cache import file_fingerprint

PLAN = Path("docs/plans/k1_paraguay_apparie.md")
RESULT = Path("results/k1_paraguay_apparie.json")


def compare(y, p, fixed, local):
    if not (
        p.shape == y.shape
        and np.isfinite(p).all()
        and (p >= 0).all()
        and (p <= 1).all()
        and y.any()
        and not y.all()
        and 0 <= fixed <= 1
        and 0 <= local <= 1
    ):
        raise ValueError("scores, seuils ou classes invalides")
    base = decisions(y, p >= fixed)
    adjusted = decisions(y, p >= local)
    rng = np.random.default_rng(42)
    diffs = {k: [] for k in base}
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if not y[i].any() or y[i].all():
            continue
        a = decisions(y[i], p[i] >= fixed)
        b = decisions(y[i], p[i] >= local)
        for k in base:
            diffs[k].append(b[k] - a[k])
    return {
        "images": len(y),
        "with_dr": int(y.sum()),
        "thresholds": [fixed, local],
        "fixed": base,
        "local": adjusted,
        "local_minus_fixed": {
            k: {"value": adjusted[k] - base[k], "ci95": np.percentile(v, [2.5, 97.5]).tolist(), "valid_draws": len(v)}
            for k, v in diffs.items()
        },
    }


def main():
    root = Path("data/raw/paraguay_dr")
    initial = json.loads(Path("results/k1_paraguay.json").read_text(encoding="utf-8"))
    adjusted = json.loads(Path("results/k1_paraguay_seuil_local.json").read_text(encoding="utf-8"))
    if (
        initial["removed_exact_duplicates_of_used_bases"]
        or file_fingerprint(root / ANNOTATIONS) != initial["labels_fingerprint"]
    ):
        raise ValueError("population différente")
    table = read_table(root)
    scores = stored_scores(K1_PARAGUAY, table["key"].to_numpy(), "fingerprint")
    grade = table["grade"].to_numpy()
    _, test = halves(grade)
    y = grade >= 1
    if test.sum() != 719 or y[test].sum() != 363 or len(y) != 1437:
        raise ValueError("coupe différente")
    fixed = initial["thresholds_fixed_on_eyepacs_validation"]["A_any_dr"]["K1"]
    local = adjusted["local_thresholds"]["K1"]
    for rows, t, reference in (
        (np.ones(len(y), dtype=bool), fixed, initial["any_dr"]),
        (test, local, adjusted["test"]),
    ):
        for k, v in decisions(y[rows], scores[rows] >= t).items():
            if abs(v - reference["point"][k + "_K1"]) > 1e-10:
                raise ValueError("résultat de référence différent")
    with single_run(RESULT) as save:
        save(
            {
                "plan": PLAN.as_posix(),
                "plan_fingerprint": file_fingerprint(PLAN),
                "status": "exploratoire par image, base déjà lue, aucune nouvelle validation",
                "scores_fingerprint": file_fingerprint(K1_PARAGUAY),
                "seed": 42,
                **compare(y[test], scores[test], fixed, local),
            }
        )


if __name__ == "__main__":
    main()
