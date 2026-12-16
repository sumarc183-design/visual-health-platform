#!/usr/bin/env python3
"""Tête de dépistage de la rétinopathie apprise sur plusieurs sites (EXPLORATOIRE, CPU).

Plan `docs/plans/depistage_multi_sites.md`, fixé le 16 décembre 2026 avant tout calcul. Chaque
site est laissé de côté à son tour ; la tête apprise sur les autres est comparée à la tête et au
seuil servis par `predict.py --dr-screening`. Passage unique ; seuls des totaux sont écrits.

    python scripts/depistage_multi_sites.py --plan-valide 2026-12-16
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from datetime import date
from pathlib import Path
from typing import NamedTuple

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.confirmation_external import CHECKPOINTS, SCREENING_HEAD, SCREENING_THRESHOLDS  # noqa: E402
from scripts.doublons_inter_bases import cross_pairs  # noqa: E402
from scripts.green_analysis import cached, external_labels  # noqa: E402
from scripts.robustness_checks import load  # noqa: E402
from src.eval.duplicates import NEAR_DUPLICATE_COSINE, independent_groups  # noqa: E402
from src.eval.metrics import _auroc, _group_resamples, rate_ci  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.classifier_head import fit_head, sigmoid_scores  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.served_head import load_served_head  # noqa: E402

PLAN = "docs/plans/depistage_multi_sites.md"
PROPOSED = date(2026, 12, 16)
RESULT = Path("results/depistage_multi_sites.json")
MODEL = "RETFound-Green"
COUNTED = ("messidor2", "idrid", "deepdrid", "fdr26")
REPORTED = ("ddr",)
VARIANTS = ("reunies", "equilibrees")
SEED, N_BOOT, CELL = 42, 1000, 1000
TARGET, MAX_LOSS, MIN_SENSITIVITY, MIN_SITES = 0.90, 0.01, 0.80, 3


class Site(NamedTuple):
    X: np.ndarray
    grade: np.ndarray  # stade ; 0/1 pour RFMiD
    groups: np.ndarray
    fit: np.ndarray  # indices d'apprentissage
    val: np.ndarray  # indices de validation (seuil)

    @property
    def y(self) -> np.ndarray:
        return (self.grade >= 1).astype(int)


def make_site(X, grade, groups) -> Site:
    """Groupes fusionnés avec les quasi-doublons, 15 % des groupes gardés pour le seuil."""
    merged = np.asarray(independent_groups(X, list(groups))[0])
    fit, val = next(GroupShuffleSplit(1, test_size=0.15, random_state=0).split(X, groups=merged))
    return Site(X, np.asarray(grade), merged, fit, val)


def load_sites(embeddings: Path, rfmid_root: Path) -> dict[str, Site]:
    train, val = load("rfmid", rfmid_root, "train"), load("rfmid", rfmid_root, "val")
    X = np.vstack([cached(embeddings, MODEL, "rfmid", d.image_keys) for d in (train, val)])
    y = np.concatenate([d.df["DR"].to_numpy(int) for d in (train, val)])
    n, rows = len(train.image_keys), np.arange(len(y))
    sites = {"rfmid": Site(X, y, rows.astype(str), rows[:n], rows[n:])}

    eye = external_labels(embeddings, "eyepacs")  # même découpage que la tête servie
    X, grade = cached(embeddings, MODEL, "eyepacs", list(eye["key"])), eye["diagnosis"].to_numpy()
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    fit, held = next(folds.split(X, (grade >= 1).astype(np.float32), groups=eye["group"]))
    sites["eyepacs"] = Site(X, grade, eye["group"].to_numpy(str), fit, held)

    for name in (*COUNTED, *REPORTED):
        prefix = "ddr_" if name == "ddr" else ""
        with np.load(f"results/confirmation_{name}.npz", allow_pickle=False) as z:
            keys, grade, groups = (z[prefix + k] for k in ("keys", "grade", "groups"))
        path = {"ddr": "ddr_crop-mask_392_retfoundgreen_statedict.npz"}.get(name, f"{name}_crop-mask_392_green.npz")
        with np.load(embeddings / path, allow_pickle=False) as z:
            row = {k: i for i, k in enumerate(z["keys"].tolist())}
            X = z["X"][[row[k] for k in keys.tolist()]].astype(np.float32)
        sites[name] = make_site(X, grade, groups)
    return sites


def linked_rows(X: np.ndarray, held: np.ndarray) -> np.ndarray:
    """Lignes de X presque identiques à une image du site laissé de côté."""
    return np.array(sorted({j for _, j in cross_pairs(held, X, NEAR_DUPLICATE_COSINE)}), dtype=int)


def training_set(parts: list[tuple[np.ndarray, np.ndarray]], variant: str) -> tuple[np.ndarray, np.ndarray]:
    if variant == "equilibrees":
        rng = np.random.default_rng(SEED)
        rows = [
            np.concatenate(
                [rng.choice(c, CELL, replace=len(c) < CELL) for c in (np.flatnonzero(y == v) for v in (0, 1))]
            )
            for _, y in parts
        ]
        parts = [(X[r], y[r]) for (X, y), r in zip(parts, rows, strict=True)]
    elif variant != "reunies":
        raise ValueError(f"variante inconnue : {variant!r}")
    return np.concatenate([X for X, _ in parts]), np.concatenate([y for _, y in parts])


def shared_threshold(validation: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Seuil le plus strict dont la sensibilité moyenne entre bases atteint TARGET.
    `validation` : (étiquettes, scores) de chaque base d'apprentissage."""
    positives = [np.sort(p[y == 1]) for y, p in validation]
    candidates = np.unique(np.concatenate(positives))
    means = np.mean([1 - np.searchsorted(p, candidates, side="left") / len(p) for p in positives], axis=0)
    return float(candidates[np.flatnonzero(means >= TARGET - 1e-12)[-1]])


def specificity_at_target(y: np.ndarray, p: np.ndarray) -> float:
    """Spécificité au seuil le plus strict qui donne une sensibilité >= TARGET sur ces images."""
    positive = np.sort(p[y == 1])[::-1]
    return float((p[y == 0] < positive[int(np.ceil(TARGET * len(positive) - 1e-9)) - 1]).mean())


def paired_draws(y, p_old, p_new, groups) -> np.ndarray:
    """Gains (AUROC, spécificité à sensibilité 0,90) de chaque tirage bootstrap."""
    return np.array(
        [
            [_auroc(y[i], p_new[i]) - _auroc(y[i], p_old[i]),
             specificity_at_target(y[i], p_new[i]) - specificity_at_target(y[i], p_old[i])]
            for i in _group_resamples(groups, N_BOOT, SEED)
        ]
    )  # fmt: skip


def interval(draws: np.ndarray) -> list[float]:
    return np.percentile(draws, [2.5, 97.5]).tolist()


def describe(site: Site, p: np.ndarray, threshold: float) -> dict:
    y, decided = site.y, p >= threshold
    return {
        "auroc": _auroc(y, p),
        "specificity_at_sensitivity_0_90": specificity_at_target(y, p),
        "threshold": threshold,
        "sensitivity": float(decided[y == 1].mean()),
        "sensitivity_ci": rate_ci(y, decided, site.groups, True, seed=SEED),
        "specificity": float((~decided[y == 0]).mean()),
        "specificity_ci": rate_ci(y, decided, site.groups, False, seed=SEED),
        "referable_sensitivity": float(decided[site.grade >= 2].mean()),
    }


def evaluate_variant(sites: dict[str, Site], held_scores: dict, served: dict, served_threshold: float) -> dict:
    """Mesures par site puis moyennes ; `held_scores[site] = (scores, seuil)`."""
    by_site, draws, points = {}, {}, {}
    for name, (p, threshold) in held_scores.items():
        site, old = sites[name], served[name]
        new_m, old_m = describe(site, p, threshold), describe(site, old, served_threshold)
        points[name] = [new_m[k] - old_m[k] for k in ("auroc", "specificity_at_sensitivity_0_90")]
        draws[name] = paired_draws(site.y, old, p, site.groups)
        by_site[name] = {
            "images": len(p),
            "groups": len(set(site.groups)),
            "multi_sites": new_m,
            "served": old_m,
            "auroc_gain": {"diff": points[name][0], "ci": interval(draws[name][:, 0])},
            "specificity_gain": {"diff": points[name][1], "ci": interval(draws[name][:, 1])},
        }
    mean_draws = np.mean([draws[s] for s in COUNTED], axis=0)
    mean_points = np.mean([points[s] for s in COUNTED], axis=0)
    gains = [{"diff": float(mean_points[k]), "ci": interval(mean_draws[:, k])} for k in (0, 1)]
    passing = [s for s in COUNTED if by_site[s]["multi_sites"]["sensitivity_ci"][0] >= MIN_SENSITIVITY]
    criteria = {
        "A_mean_auroc_gain": bool(gains[0]["ci"][0] > 0),
        "B_no_site_loses": bool(min(points[s][0] for s in COUNTED) >= -MAX_LOSS),
        "C_mean_specificity_gain": bool(gains[1]["ci"][0] > 0),
        "D_transported_threshold": len(passing) >= MIN_SITES,
    }
    return {
        "mean_auroc": float(np.mean([by_site[s]["multi_sites"]["auroc"] for s in COUNTED])),
        "mean_auroc_served": float(np.mean([by_site[s]["served"]["auroc"] for s in COUNTED])),
        "mean_auroc_gain": gains[0],
        "mean_specificity_gain": gains[1],
        "sites_with_transported_threshold": passing,
        "criteria": criteria,
        "all_met": all(criteria.values()),
        "by_site": by_site,
    }


def leave_site_out(sites: dict[str, Site], held: str, variant: str) -> tuple[np.ndarray, float, dict]:
    parts, kept, removed = [], {}, {}
    for name, site in sites.items():
        if name == held:
            continue
        linked = linked_rows(site.X, sites[held].X)
        fit = np.setdiff1d(site.fit, linked)
        kept[name] = np.setdiff1d(site.val, linked)
        removed[name] = len(linked)
        parts.append((site.X[fit], site.y[fit]))
    X, y = training_set(parts, variant)
    with contextlib.redirect_stdout(io.StringIO()):
        head = fit_head(X.astype(np.float32), y[:, None].astype(np.float32), seed=SEED)
    validation = [(sites[n].y[v], sigmoid_scores(head, sites[n].X[v])[:, 0]) for n, v in kept.items()]
    return sigmoid_scores(head, sites[held].X)[:, 0], shared_threshold(validation), removed


def analyse(sites: dict[str, Site], served: dict, served_threshold: float) -> dict:
    variants, removed = {}, {}
    for variant in VARIANTS:
        scores = {}
        for held in (*COUNTED, *REPORTED):
            p, threshold, removed[held] = leave_site_out(sites, held, variant)
            scores[held] = (p, threshold)
            print(f"{variant} / {held} : calculé", flush=True)
        variants[variant] = evaluate_variant(sites, scores, served, served_threshold)
    chosen = max(VARIANTS, key=lambda v: variants[v]["mean_auroc"])  # égalité : la première
    return {
        "chosen": chosen,
        "criteria": variants[chosen]["criteria"],
        "all_met": variants[chosen]["all_met"],
        "training_images_removed_as_duplicates": removed,
        "variants": variants,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan-valide", required=True)
    parser.add_argument("--rfmid-root", type=Path, default=Path("data/raw/rfmid"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()
    if date.fromisoformat(args.plan_valide) < PROPOSED:
        raise SystemExit(f"--plan-valide doit être >= {PROPOSED}")
    run = run_info()
    with single_run(RESULT) as save:
        sites = load_sites(args.embeddings, args.rfmid_root)
        head = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
        served = {name: head.probabilities(sites[name].X)[:, 0] for name in (*COUNTED, *REPORTED)}
        for name in COUNTED:  # la tête servie doit redonner les scores archivés des confirmations
            with np.load(f"results/confirmation_{name}.npz", allow_pickle=False) as z:
                if not np.allclose(z["p_dr_screening"], served[name], atol=1e-4):
                    raise ValueError(f"{name} : scores de la tête servie différents de la confirmation")
        threshold = head.thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"]
        report = analyse(sites, served, threshold)
        save(
            {
                "status": "exploratoire : bases déjà lues",
                "plan": f"{PLAN}, validé par Marc le {args.plan_valide}, avant tout calcul",
                "run": run,
                "dr_screening_identity": head.identity,
                **report,
            }
        )
    print("Variante retenue :", report["chosen"], report["criteria"])


if __name__ == "__main__":
    main()
