#!/usr/bin/env python3
"""Seconde lecture de la validation qualité sur DDR, et utilité de l'alerte pour le dépistage (CPU).

**Seconde lecture, après le calcul du plan** (`scripts/quality_ddr_validation.py`, plan
`6eb7245`, critères lus le 20 novembre 2026 : les deux sont atteints). Rien ici ne change
ces critères ni leur conclusion. Ajouté le 20 novembre au soir à la demande de Marc, pour
une vue plus complète que l'AUROC : ces mesures décrivent, elles ne valident rien.

DDR (mêmes scores que le plan, détecteur du 10 nov. appliqué tel quel) :
- à plusieurs seuils : sensibilité, spécificité, VPP, VPN, F1, part d'images signalées,
  avec IC par bootstrap sur les groupes horaires (1 000 tirages) ;
- AUPRC et score de Brier avec IC ; calibration par déciles de score ;
- fausses alertes au seuil 0,989 par stade de rétinopathie, avec IC ;
- recalibration par site : seuil donnant 10 % de fausses alertes sur l'entraînement DDR,
  appliqué au test DDR (simule un site qui règle son seuil sur ses propres images) ;
- robustesse des IC au découpage en groupes : groupes horaires à 2, 5 et 10 minutes ;
- avec `--current-check` (calcul Kaggle, `scripts/quality_ddr_kaggle_extras.py`) : le
  contrôle déjà servi par `predict.py` (flou, résolution) sur les mêmes images, AUROC et
  taux comparés au détecteur proposé, écart d'AUROC avec IC.

DeepDRiD (utilité de l'alerte, exploratoire) : sur les images de validation et
d'évaluation (le détecteur n'a appris que sur l'entraînement), le dépistage servi
(`predict.py --dr-screening`, scores archivés de `results/confirmation_deepdrid.npz`)
est-il moins bon sur les images signalées à 0,989 ? AUROC, sensibilité et spécificité
pour les images signalées et non signalées, écart avec IC par patient. Pas sur DDR :
Green a vu DDR à son pré-entraînement. Peu d'images signalées : IC larges.

Exemple :
    python scripts/quality_ddr_second_reading.py --embeddings embeddings
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.quality_ddr_validation import DDR_CACHE, DEEPDRID_CACHE, DETECTOR, WARNING_THRESHOLD, Detector, load_cache  # noqa: E402
from src.data.ddr_dataset import time_groups  # noqa: E402
from src.eval.metrics import _group_resamples  # noqa: E402
from src.eval.predictions import check_gap  # noqa: E402
from src.eval.provenance import json_safe, run_info  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

THRESHOLDS = (0.5, 0.9, WARNING_THRESHOLD, 0.995)
TARGET_FALSE_ALERTS = 0.10
N_BOOT = 1000
DEEPDRID_SNAPSHOT = Path("results/confirmation_deepdrid.npz")
DEEPDRID_RESULTS = Path("results/confirmation_deepdrid.json")


def ci(draws: list[float]) -> list[float]:
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    return np.percentile(d, [2.5, 97.5]).tolist() if len(d) else [float("nan")] * 2


def confusion(y: np.ndarray, flags: np.ndarray) -> dict:
    tp = int((flags & (y == 1)).sum())
    fp = int((flags & (y == 0)).sum())
    fn = int((~flags & (y == 1)).sum())
    tn = int((~flags & (y == 0)).sum())

    def ratio(a: int, b: int) -> float:
        return a / b if b else float("nan")

    return {
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp),
        "npv": ratio(tn, tn + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "flagged_share": ratio(tp + fp, len(y)),
    }


def with_ci(point: dict, draws: list[dict]) -> dict:
    return {k: {"value": v, "ci": ci([d[k] for d in draws])} for k, v in point.items()}


def ddr_measures(y: np.ndarray, p: np.ndarray, level: np.ndarray, groups: list[str]) -> dict:
    """Toutes les mesures DDR sur les mêmes tirages bootstrap."""

    def stats(i: np.ndarray) -> dict:
        yi, pi, li = y[i], p[i], level[i]
        out = {f"t{t}": confusion(yi, pi >= t) for t in THRESHOLDS}
        out["auprc"] = average_precision_score(yi, pi)
        out["brier"] = float(np.mean((pi - yi) ** 2))
        out["false_alerts_by_grade"] = {
            int(g): float((pi[li == g] >= WARNING_THRESHOLD).mean()) if (li == g).any() else float("nan")
            for g in range(5)
        }
        return out

    point = stats(np.arange(len(y)))
    draws = [stats(i) for i in _group_resamples(groups, N_BOOT, 0)]
    report = {
        "at_thresholds": {str(t): with_ci(point[f"t{t}"], [d[f"t{t}"] for d in draws]) for t in THRESHOLDS},
        "auprc": {"value": point["auprc"], "ci": ci([d["auprc"] for d in draws]), "chance": float(y.mean())},
        "brier": {"value": point["brier"], "ci": ci([d["brier"] for d in draws])},
        "false_alerts_by_grade": {
            str(g): {
                "images": int((level == g).sum()),
                "value": point["false_alerts_by_grade"][g],
                "ci": ci([d["false_alerts_by_grade"][g] for d in draws]),
            }
            for g in range(5)
        },
    }
    return report


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return [
        {
            "score_range": [float(edges[b]), float(edges[b + 1])],
            "images": int((which == b).sum()),
            "mean_score": float(p[which == b].mean()),
            "observed_ungradable": float(y[which == b].mean()),
        }
        for b in range(bins)
        if (which == b).any()
    ]


def site_recalibration(labels: pd.DataFrame, y: np.ndarray, p: np.ndarray, groups: list[str]) -> dict:
    """Seuil réglé sur l'entraînement DDR (10 % de fausses alertes), mesuré sur le test DDR."""
    train = (labels["split"] == "train").to_numpy()
    test = (labels["split"] == "test").to_numpy()
    threshold = float(np.quantile(p[train & (y == 0)], 1 - TARGET_FALSE_ALERTS))
    g_test = [g for g, k in zip(groups, test, strict=True) if k]
    y_t, p_t = y[test], p[test]
    point = confusion(y_t, p_t >= threshold)
    draws = [confusion(y_t[i], p_t[i] >= threshold) for i in _group_resamples(g_test, N_BOOT, 0)]
    return {
        "threshold_from_ddr_train": threshold,
        "target_false_alerts": TARGET_FALSE_ALERTS,
        "ddr_test": with_ci(point, draws),
        "ddr_test_at_0_989": confusion(y_t, p_t >= WARNING_THRESHOLD),
    }


def group_robustness(labels: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> dict:
    images = [k.split("/")[-1] for k in labels["key"]]
    flags = p >= WARNING_THRESHOLD
    out = {}
    for seconds in (120, 300, 600):
        groups = time_groups(images, gap_seconds=seconds)
        sizes = pd.Series(groups).value_counts()
        aurocs, fas = [], []
        for i in _group_resamples(groups, N_BOOT, 0):
            aurocs.append(roc_auc_score(y[i], p[i]))
            fas.append(float(flags[i][y[i] == 0].mean()))
        out[f"{seconds}s"] = {
            "groups": int(len(sizes)),
            "images_per_group": {
                "median": float(sizes.median()),
                "p95": float(sizes.quantile(0.95)),
                "max": int(sizes.max()),
                "singletons": int((sizes == 1).sum()),
            },
            "auroc_ci": ci(aurocs),
            "false_alerts_ci": ci(fas),
        }
    same = time_groups(images, gap_seconds=120) == list(labels["group"].astype(str))
    out["120s_matches_plan_groups"] = bool(same)
    return out


def screening_by_flag(embeddings: Path, detector: Detector) -> dict:
    """Dépistage servi sur DeepDRiD : images signalées par le détecteur contre les autres."""
    z = np.load(DEEPDRID_SNAPSHOT, allow_pickle=False)
    keys = [str(k) for k in z["keys"]]
    keep = np.array([k.split("/")[1] in ("val", "eval") for k in keys])
    X, _ = load_cache(
        embeddings / "quality_dinov2_vitb14.npz", [k for k, m in zip(keys, keep, strict=True) if m], DEEPDRID_CACHE
    )
    q = detector(X)
    y = (z["grade"][keep] >= 1).astype(int)
    p = z["p_dr_screening"][keep].astype(np.float64)
    groups = list(z["groups"][keep])
    good = z["good_quality"][keep]
    threshold = json.loads(DEEPDRID_RESULTS.read_text(encoding="utf-8"))["dr_screening_threshold"]
    flagged = q >= WARNING_THRESHOLD

    def measures(i: np.ndarray) -> dict:
        out = {}
        for name, m in (("flagged", flagged[i]), ("not_flagged", ~flagged[i])):
            yi, pi = y[i][m], p[i][m]
            ok = 0 < yi.sum() < len(yi)
            c = confusion(yi, pi >= threshold)
            out[name] = {
                "auroc": roc_auc_score(yi, pi) if ok else float("nan"),
                "sensitivity": c["sensitivity"],
                "specificity": c["specificity"],
            }
        out["diff"] = {k: out["not_flagged"][k] - out["flagged"][k] for k in out["flagged"]}
        return out

    point = measures(np.arange(len(y)))
    draws = [measures(i) for i in _group_resamples(groups, N_BOOT, 0)]
    return {
        "images": int(len(y)),
        "patients": len(set(groups)),
        "n_flagged": int(flagged.sum()),
        "n_flagged_with_any_dr": int((flagged & (y == 1)).sum()),
        "expert_insufficient_among_flagged": float((~good[flagged]).mean()),
        "expert_insufficient_among_not_flagged": float((~good[~flagged]).mean()),
        "screening_threshold": threshold,
        **{
            part: {k: {"value": v, "ci": ci([d[part][k] for d in draws])} for k, v in point[part].items()}
            for part in ("flagged", "not_flagged", "diff")
        },
    }


def current_check(labels: pd.DataFrame, y: np.ndarray, p: np.ndarray, groups: list[str], path: Path) -> dict:
    """Contrôle déjà servi par `predict.py` (flou, résolution) contre le détecteur proposé, mêmes images."""
    cur = pd.read_csv(path).set_index("key").loc[labels["key"]]
    blur = cur["blur_score"].to_numpy(dtype=float)
    refused = cur["usable"].to_numpy() == 0
    flags = p >= WARNING_THRESHOLD

    def stats(i: np.ndarray) -> dict:
        a_cur, a_new = roc_auc_score(y[i], -blur[i]), roc_auc_score(y[i], p[i])
        c_cur, c_new = confusion(y[i], refused[i]), confusion(y[i], flags[i])
        return {
            "auroc_current_blur": a_cur,
            "auroc_proposed": a_new,
            "auroc_diff": a_new - a_cur,
            "current_sensitivity": c_cur["sensitivity"],
            "current_false_alerts": 1 - c_cur["specificity"],
            "current_ppv": c_cur["ppv"],
            "proposed_sensitivity": c_new["sensitivity"],
            "proposed_false_alerts": 1 - c_new["specificity"],
        }

    point = stats(np.arange(len(y)))
    draws = [stats(i) for i in _group_resamples(groups, N_BOOT, 0)]
    return {
        "file_sha256": file_fingerprint(path),
        "refused_by_current": int(refused.sum()),
        **{k: {"value": v, "ci": ci([d[k] for d in draws])} for k, v in point.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--out", type=Path, default=Path("results/quality_ddr_second_reading.json"))
    parser.add_argument(
        "--current-check", type=Path, default=None, help="quality_ddr_current_check.csv (Kaggle) : comparaison"
    )
    args = parser.parse_args()

    detector = Detector(DETECTOR)
    labels = pd.read_csv(args.embeddings / "quality_ddr_labels.csv")
    X, _ = load_cache(args.embeddings / "quality_ddr_dinov2_vitb14.npz", list(labels["key"]), DDR_CACHE)
    p = detector(X)
    plan = json.loads(Path("results/quality_ddr_validation.json").read_text(encoding="utf-8"))
    check_gap(abs(roc_auc_score(labels["ungradable"], p) - plan["auroc"]["auroc"]), 1e-12, "scores DDR ≠ plan")
    y = labels["ungradable"].to_numpy()
    level = labels["level"].to_numpy()
    groups = list(labels["group"].astype(str))

    report = {
        "run": run_info(),
        "status": "seconde lecture, après lecture des critères du plan (quality_ddr_validation.py) ; descriptif",
        "inputs": {
            "detector_sha256": file_fingerprint(DETECTOR),
            "labels_sha256": file_fingerprint(args.embeddings / "quality_ddr_labels.csv"),
            "embeddings_sha256": file_fingerprint(args.embeddings / "quality_ddr_dinov2_vitb14.npz"),
            "deepdrid_snapshot_sha256": file_fingerprint(DEEPDRID_SNAPSHOT),
        },
        "ddr": ddr_measures(y, p, level, groups),
        "ddr_calibration": calibration(y, p),
        "ddr_site_recalibration": site_recalibration(labels, y, p, groups),
        "ddr_group_robustness": group_robustness(labels, y, p),
        "deepdrid_screening_by_flag": screening_by_flag(args.embeddings, detector),
    }
    if args.current_check:
        report["ddr_vs_current_check"] = current_check(labels, y, p, groups, args.current_check)
    report = json_safe(report)  # null = métrique indéfinie (constat N4 du 23 nov.)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("run", "inputs")}, indent=1, ensure_ascii=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
