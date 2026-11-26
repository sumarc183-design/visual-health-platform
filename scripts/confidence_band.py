#!/usr/bin/env python3
"""Score de confiance : zone « à revoir » autour du seuil des deux décisions servies (CPU).

Plan : `docs/plans/score_de_confiance.md`, validé par le tuteur le 26 novembre 2026, avant
tout calcul. Passage unique, rien n'est réglé après lecture.

- Distance au seuil : |logit(score) - logit(seuil)|.
- Bande « à revoir » : distance < w, w choisi sur la validation pour qu'une part k des
  images y tombe (k = 5, 10, 20 % ; valeur principale 10 %), puis appliqué tel quel aux tests.
- Rétine (`--dr-screening`, toute rétinopathie, stade >= 1) : validation EyePACS (scores de
  la tête servie, seuil archivé vérifié), tests DeepDRiD et Messidor-2 (scores archivés).
- Peau (tête servie P, mélanome, seuil « sensibilité ») : validation ISIC 2019 (seuil archivé
  vérifié), test externe MILK10k (critère) et test ISIC 2019 (même source, sans critère).

Mesures sur chaque test et pour chaque k : part réelle dans la bande, sensibilité et
spécificité hors bande contre tous les cas (écart apparié), malades dans la bande. IC à 95 % :
bootstrap apparié, 1 000 tirages, graine 42, par patient (DeepDRiD, Messidor-2), par lésion
(MILK10k), par image (ISIC 2019). ECE (15 classes) à titre descriptif.

Critère (k = 10 %, chaque test externe de la modalité) : écart de spécificité à borne basse
> 0 ; écart de sensibilité à borne basse >= -0,01 ; part réelle dans la bande entre 5 et 20 %.

Sortie : `results/confidence_band.json` (totaux seulement, rien par image).

Exemple :
    python scripts/confidence_band.py --embeddings embeddings
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.decision import choose_threshold, expected_calibration_error  # noqa: E402
from src.eval.predictions import check_gap  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402

PLAN = "docs/plans/score_de_confiance.md (validé par le tuteur le 26 nov. 2026)"
SEED = 42
N_BOOT = 1000
FRACTIONS = (0.05, 0.10, 0.20)
MAIN = 0.10
SENS_MARGIN = -0.01
BAND_RANGE = (0.05, 0.20)
ECE_BINS = 15
TOLERANCE = 1e-6
EPS = 1e-7
MEL = 0


def logit(p: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def distance(p: np.ndarray, threshold: float) -> np.ndarray:
    return np.abs(logit(p) - logit(threshold))


def band_widths(p_val: np.ndarray, threshold: float, fractions=FRACTIONS) -> dict[str, float]:
    """Largeur w telle qu'une part k des images de validation ait une distance < w."""
    d = distance(p_val, threshold)
    return {f"{k:.2f}": float(np.quantile(d, k)) for k in fractions}


def _rates(y: np.ndarray, positive: np.ndarray, keep: np.ndarray) -> tuple[float, float]:
    yk, pk = y[keep], positive[keep]
    sens = pk[yk == 1].mean() if (yk == 1).any() else np.nan
    spec = (~pk[yk == 0]).mean() if (yk == 0).any() else np.nan
    return float(sens), float(spec)


def band_stats(y: np.ndarray, p: np.ndarray, threshold: float, width: float) -> dict:
    positive = p >= threshold
    in_band = distance(p, threshold) < width
    everyone = np.ones(len(y), bool)
    sens_all, spec_all = _rates(y, positive, everyone)
    sens_kept, spec_kept = _rates(y, positive, ~in_band)
    return {
        "fraction_in_band": float(in_band.mean()),
        "sens_all": sens_all,
        "spec_all": spec_all,
        "sens_kept": sens_kept,
        "spec_kept": spec_kept,
        "sens_diff": sens_kept - sens_all,
        "spec_diff": spec_kept - spec_all,
    }


def evaluate(y: np.ndarray, p: np.ndarray, clusters: np.ndarray, threshold: float, width: float) -> dict:
    """Mesures pour une largeur, IC par bootstrap apparié sur les grappes."""
    y = np.asarray(y).astype(int)
    point = band_stats(y, p, threshold, width)
    in_band = distance(p, threshold) < width
    point["n"] = int(len(y))
    point["positives_in_band"] = int(y[in_band].sum())
    point["positives_in_band_missed_by_current_decision"] = int((y[in_band] & (p[in_band] < threshold)).sum())
    point["negatives_in_band"] = int((1 - y[in_band]).sum())
    ids, inverse = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    rng = np.random.default_rng(SEED)
    draws = {"sens_diff": [], "spec_diff": [], "fraction_in_band": []}
    skipped = 0
    for _ in range(N_BOOT):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        s = band_stats(y[idx], p[idx], threshold, width)
        if not all(np.isfinite(s[k]) for k in draws):
            skipped += 1
            continue
        for k in draws:
            draws[k].append(s[k])
    point["ci95"] = {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in draws.items()}
    point["bootstrap_skipped"] = skipped
    return point


def criterion(main: dict) -> dict:
    ci = main["ci95"]
    checks = {
        "specificity_gain": bool(ci["spec_diff"][0] > 0),
        "sensitivity_not_lower": bool(ci["sens_diff"][0] >= SENS_MARGIN),
        "band_transposable": bool(BAND_RANGE[0] <= main["fraction_in_band"] <= BAND_RANGE[1]),
    }
    return checks | {"met": all(checks.values())}


def test_base(y, p, clusters, threshold: float, widths: dict, with_criterion: bool) -> dict:
    out = {
        "n": int(len(y)),
        "positives": int(np.sum(y)),
        "ece_15": expected_calibration_error(np.asarray(y, float), p, ECE_BINS),
        "bands": {k: evaluate(y, p, clusters, threshold, w) for k, w in widths.items()},
    }
    if with_criterion:
        out["criterion_k10"] = criterion(out["bands"][f"{MAIN:.2f}"])
    return out


def retina(embeddings: Path, deepdrid: Path, messidor: Path) -> dict:
    from sklearn.model_selection import StratifiedGroupKFold

    from scripts.confirmation_external import CHECKPOINTS, SCREENING_HEAD, SCREENING_THRESHOLDS
    from scripts.dr_screening_sensitivity import MODEL, TARGET
    from scripts.green_analysis import cached, external_labels
    from src.models.embedding_cache import file_fingerprint
    from src.pipeline.served_head import load_served_head

    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    threshold = served.thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"]
    eye = external_labels(embeddings, "eyepacs")
    X = cached(embeddings, MODEL, "eyepacs", list(eye["key"]))
    y = (eye["diagnosis"].to_numpy() >= 1).astype(np.float32)
    _, held = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, groups=eye["group"]))
    p_val = served.probabilities(X[held])[:, 0]
    reproduced = choose_threshold(y[held], p_val, "sensitivity", TARGET)
    check_gap(abs(reproduced - threshold), TOLERANCE, "la validation EyePACS ne redonne pas le seuil archivé")
    p_val = p_val.astype(np.float64)
    widths = band_widths(p_val, threshold)
    report = {
        "decision": "rétinopathie à adresser, par image (--dr-screening), stade >= 1",
        "served_head": served.identity,
        "threshold": threshold,
        "validation": {"base": "EyePACS", "n": int(len(held)), "threshold_reproduced": reproduced},
        "widths_logit": widths,
    }
    for name, path in (("deepdrid", deepdrid), ("messidor2", messidor)):
        d = np.load(path)
        report[name] = test_base(
            (d["grade"] >= 1).astype(int), d["p_dr_screening"].astype(np.float64), d["groups"], threshold, widths, True
        )
    return report


def skin(val: Path, milk: Path, isic_test: Path, thresholds: Path) -> dict:
    decision = json.loads(thresholds.read_text(encoding="utf-8"))
    threshold = decision["classes"]["MEL"]["threshold_sensitivity"]["threshold"]
    target = decision["target_sensitivity"]
    with np.load(val) as v:
        y_val, p_val = v["targets"][:, MEL].astype(int), v["scores_P"][:, MEL].astype(np.float64)
    reproduced = choose_threshold(y_val, p_val, "sensitivity", target)
    check_gap(abs(reproduced - threshold), TOLERANCE, "la validation ISIC 2019 ne redonne pas le seuil archivé")
    widths = band_widths(p_val, threshold)
    report = {
        "decision": "mélanome, tête servie P, seuil « sensibilité »",
        "head_sha256": decision["head_sha256"],
        "threshold": threshold,
        "validation": {"base": "ISIC 2019, validation", "n": int(len(y_val)), "threshold_reproduced": reproduced},
        "widths_logit": widths,
    }
    for name, path, crit in (("milk10k_dermoscopic", milk, True), ("isic2019_test_same_source", isic_test, False)):
        with np.load(path) as z:
            keep = ~z["excluded"] if "excluded" in z.files else np.ones(len(z["keys"]), bool)
            y = z["targets"][keep, MEL].astype(int)
            p = z["scores_P"][keep, MEL].astype(np.float64)
            report[name] = test_base(y, p, z["groups"][keep], threshold, widths, crit)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--deepdrid", type=Path, default=Path("results/confirmation_deepdrid.npz"))
    parser.add_argument("--messidor2", type=Path, default=Path("results/confirmation_messidor2.npz"))
    parser.add_argument("--skin-val", type=Path, default=Path("results/panderm_snapshot_isic2019_val.npz"))
    parser.add_argument("--milk10k", type=Path, default=Path("results/panderm_snapshot_milk10k.npz"))
    parser.add_argument("--isic-test", type=Path, default=Path("results/panderm_snapshot_isic2019_test.npz"))
    parser.add_argument("--skin-thresholds", type=Path, default=Path("results/decision_isic2019_panderm.json"))
    parser.add_argument("--out", type=Path, default=Path("results/confidence_band.json"))
    args = parser.parse_args()

    report = {
        "plan": PLAN,
        "run": run_info(),
        "rules": {
            "distance": "|logit(score) - logit(seuil)|",
            "fractions": list(FRACTIONS),
            "main_fraction": MAIN,
            "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "paired": True},
            "criterion": "k = 10 % : borne basse écart spécificité > 0 ; borne basse écart sensibilité >= -0,01 ; "
            "part réelle dans la bande entre 5 et 20 %",
            "ece_bins": ECE_BINS,
        },
        "retina": retina(args.embeddings, args.deepdrid, args.messidor2),
        "skin": skin(args.skin_val, args.milk10k, args.isic_test, args.skin_thresholds),
    }
    report["retina"]["criterion_met"] = all(
        report["retina"][b]["criterion_k10"]["met"] for b in ("deepdrid", "messidor2")
    )
    report["skin"]["criterion_met"] = report["skin"]["milk10k_dermoscopic"]["criterion_k10"]["met"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    for modality, bases in (
        ("retina", ("deepdrid", "messidor2")),
        ("skin", ("milk10k_dermoscopic", "isic2019_test_same_source")),
    ):
        print(f"\n{modality} : seuil {report[modality]['threshold']:.4f}, largeurs {report[modality]['widths_logit']}")
        for base in bases:
            r = report[modality][base]
            print(f"  {base} (n {r['n']}, positifs {r['positives']}, ECE {r['ece_15']:.3f})")
            for k, b in r["bands"].items():
                ci = b["ci95"]
                missed = b["positives_in_band_missed_by_current_decision"]
                print(
                    f"    k {k} : dans la bande {b['fraction_in_band']:.3f} ; "
                    f"sens {b['sens_all']:.3f} -> {b['sens_kept']:.3f} "
                    f"[{ci['sens_diff'][0]:+.3f} ; {ci['sens_diff'][1]:+.3f}] ; spéc {b['spec_all']:.3f} -> "
                    f"{b['spec_kept']:.3f} [{ci['spec_diff'][0]:+.3f} ; {ci['spec_diff'][1]:+.3f}] ; "
                    f"malades dans la bande {b['positives_in_band']} (manqués {missed})"
                )
            if "criterion_k10" in r:
                print(f"    critère k = 10 % : {r['criterion_k10']}")
        print(f"  critère atteint : {report[modality]['criterion_met']}")


if __name__ == "__main__":
    main()
