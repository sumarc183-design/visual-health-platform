#!/usr/bin/env python3
"""Plan `docs/plans/k1_calibration.md` : calibration propre à K1 (toute rétinopathie, stade ≥ 1).

Question 1 : score brut. Question 2 : Platt appris sur la validation EyePACS de K1, appliqué tel
quel. Question 3 : Platt appris sur la moitié « réglage » du site, mesuré sur « test ». ECE à 15
classes d'égal effectif ; IC à 95 % par bootstrap sur l'unité de tirage (1 000 tirages, graine 42),
apparié pour les écarts. Critère : ECE ≤ 0,05, comme le plan de Jichi (et, pour 2 et 3, borne
haute de l'écart après − avant < 0). Scores de K1 déjà calculés, aucune inférence ; totaux seulement.

    python scripts/k1_calibration.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.adaptation_fdr26 import split_patients  # noqa: E402
from scripts.green_analysis import external_labels  # noqa: E402
from scripts.green_etape1 import K1_FINGERPRINT, K1_JICHI  # noqa: E402
from scripts.green_etape2 import exact_duplicates  # noqa: E402
from scripts.green_etape2 import read_table as mmrdr_table  # noqa: E402
from scripts.k1_depistage import K1_MMRDR, K1_VALIDATION, stored_scores  # noqa: E402
from scripts.k1_par_patient import DEEPDRID, MESSIDOR, k1_scores  # noqa: E402
from scripts.k1_paraguay import read_table as paraguay_table  # noqa: E402
from scripts.k1_paraguay_seuil_local import K1_PARAGUAY, halves  # noqa: E402
from scripts.k1_sustech import read_table as sustech_table  # noqa: E402
from scripts.modele_classique import check_split, eyepacs_split  # noqa: E402
from scripts.recalibration_site import Platt, logit  # noqa: E402
from scripts.valeur_ajoutee import jichi_split  # noqa: E402
from src.eval.decision import brier_score, expected_calibration_error, reliability_curve  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402

PLAN = "docs/plans/k1_calibration.md"
RESULT = Path("results/k1_calibration.json")
K1_SUSTECH = Path("embeddings/green_adapte/k1_sustech.npz")
SEED, N_BOOT, BINS = 42, 1000, 15
ECE_MAX, MIN_CLASS = 0.05, 100


class Base:
    """Une base : stade ≥ 1 (y), score brut de K1 (p), unité de tirage (groups), moitiés éventuelles."""

    def __init__(self, y, p, groups, unit: str, halves_=None):
        self.y = np.asarray(y, dtype=int)
        self.p = np.asarray(p, dtype=np.float64)
        self.groups = np.asarray(groups).astype(str)
        self.unit = unit
        self.halves = halves_
        if not len(self.y) == len(self.p) == len(self.groups):
            raise ValueError("étiquettes, scores et unités de longueurs différentes")
        if not np.isfinite(self.p).all() or (self.p < 0).any() or (self.p > 1).any():
            raise ValueError("score hors de [0, 1]")


def draws(groups: np.ndarray, seed: int = SEED):
    """Tirages bootstrap de l'unité (patient ou image), mêmes tirages pour tout ce qui est apparié."""
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    rows = np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1)
    for _ in range(N_BOOT):
        yield np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])


def ece(y, p) -> float:
    return expected_calibration_error(y, p, BINS)


def slope_intercept(y, p) -> dict[str, float]:
    model = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
    return {"slope": float(model.coef_[0, 0]), "intercept": float(model.intercept_[0])}


def describe(y, p, groups) -> dict:
    """ECE et son IC, plus les mesures sans critère."""
    values = [ece(y[i], p[i]) for i in draws(groups)]
    return {
        "n": int(len(y)),
        "n_positive": int(y.sum()),
        "ece": ece(y, p),
        "ece_ci95": np.percentile(values, [2.5, 97.5]).tolist(),
        "brier": brier_score(y, p),
        "mean_probability": float(p.mean()),
        "observed_rate": float(y.mean()),
        **slope_intercept(y, p),
        "reliability": reliability_curve(y, p, BINS),
    }


def paired_gain(y, before, after, groups) -> dict:
    """ECE après − avant, mêmes tirages pour les deux."""
    values = [ece(y[i], after[i]) - ece(y[i], before[i]) for i in draws(groups)]
    return {"diff": ece(y, after) - ece(y, before), "ci95": np.percentile(values, [2.5, 97.5]).tolist()}


def recalibrated(y, before, after, groups) -> dict:
    out = {"after": describe(y, after, groups), "after_minus_before": paired_gain(y, before, after, groups)}
    out["met"] = bool(out["after"]["ece"] <= ECE_MAX and out["after_minus_before"]["ci95"][1] < 0)
    return out


def evaluate(base: Base, global_platt: Platt) -> dict:
    raw = describe(base.y, base.p, base.groups)
    out = {
        "unit": base.unit,
        "q1_raw": {**raw, "met": bool(raw["ece"] <= ECE_MAX)},
        "q2_global": recalibrated(base.y, base.p, global_platt(base.p), base.groups),
    }
    if base.halves is None:
        out["q3_local"] = {"skipped": "scores de K1 disponibles sur la moitié « test » seulement"}
        return out
    tune, test = base.halves
    y, p, g = base.y[test], base.p[test], base.groups[test]
    local = Platt(base.y[tune], base.p[tune])
    q3 = {"platt": {"a": local.a, "b": local.b}, "n_tune": int(tune.sum())}
    q3.update(recalibrated(y, p, local(p), g))
    if min(int(y.sum()), int((1 - y).sum())) < MIN_CLASS:
        q3["met"] = None
        q3["note"] = f"moins de {MIN_CLASS} positifs ou négatifs dans « test » : sans verdict"
    out["q3_local"] = q3
    return out


def eyepacs_validation(embeddings_dir: Path) -> Base:
    eye = external_labels(embeddings_dir, "eyepacs")
    grade = eye["diagnosis"].to_numpy()
    _, held = eyepacs_split((grade >= 1).astype(np.float32), list(eye["group"]))
    check_split(held)
    with np.load(K1_VALIDATION) as validation:
        if list(validation["keys"]) != list(eye["key"].iloc[held]):
            raise ValueError("validation EyePACS : autres images que celles de K1")
        p = validation["p"].astype(np.float64)
    return Base(grade[held] >= 1, p, eye["group"].to_numpy()[held], "patient")


def confirmation_base(path: Path, name: str) -> Base:
    with np.load(path, allow_pickle=False) as d:
        keys, groups, grade = d["keys"], d["groups"], d["grade"]
    return Base(grade >= 1, k1_scores(name, keys), groups, "patient", split_patients(groups, grade, SEED))


def by_image(grade, p, keys) -> Base:
    grade = np.asarray(grade)
    return Base(grade >= 1, p, keys, "image", halves(grade, SEED))


def load_bases(args) -> dict[str, Base]:
    bases: dict[str, Base] = {}
    mmrdr, _ = mmrdr_table(args.mmrdr_root)
    keys = mmrdr["key"].to_numpy()
    bases["mmrdr"] = by_image(mmrdr["grade"].to_numpy(), stored_scores(K1_MMRDR, keys, "fingerprint"), keys)
    sustech, _ = sustech_table(args.sustech_root)
    p = stored_scores(K1_SUSTECH, sustech["key"].to_numpy(), "fingerprint")
    kept = sustech["grade"].to_numpy() != 5  # stade 5 (traités) exclu, comme le plan « à adresser »
    bases["sustech"] = by_image(sustech["grade"].to_numpy()[kept], p[kept], sustech["key"].to_numpy()[kept])
    table = paraguay_table(args.paraguay_root)
    kept = table.drop(index=exact_duplicates(table["path"].tolist(), args.paraguay_root.parent)).reset_index(drop=True)
    grade = kept["grade"].to_numpy()
    p = stored_scores(K1_PARAGUAY, kept["key"].to_numpy(), "fingerprint")
    bases["paraguay"] = Base(grade >= 1, p, kept["key"].to_numpy(), "image", halves(grade, SEED))
    bases["deepdrid"] = confirmation_base(DEEPDRID, "deepdrid")
    bases["messidor2"] = confirmation_base(MESSIDOR, "messidor2")
    jichi, _, test = jichi_split(args.jichi_root)
    part = jichi[test].reset_index(drop=True)
    p = stored_scores(K1_JICHI, part["key"].to_numpy(), "k1")
    bases["jichi_test"] = Base(part["grade"].to_numpy() >= 1, p, part["group"].to_numpy(), "patient")
    return bases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mmrdr-root", type=Path, default=Path("data/raw/mmrdr"))
    parser.add_argument("--sustech-root", type=Path, default=Path("data/raw/sustech_sysu"))
    parser.add_argument("--paraguay-root", type=Path, default=Path("data/raw/paraguay_dr"))
    parser.add_argument("--jichi-root", type=Path, default=Path("data/raw/jichi"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique")

    # Tout ce qui ne mesure rien est préparé et contrôlé avant la réservation.
    validation = eyepacs_validation(args.embeddings)
    bases = load_bases(args)

    with single_run(RESULT) as save:
        global_platt = Platt(validation.y, validation.p)
        measured = {name: evaluate(base, global_platt) for name, base in bases.items()}
        report = {
            "plan": PLAN,
            "status": "bases déjà lues pour K1 : pas une validation indépendante",
            "run": run_info(),
            "k1_fingerprint": K1_FINGERPRINT,
            "global_platt_on_eyepacs_validation": {
                "a": global_platt.a,
                "b": global_platt.b,
                "n": int(len(validation.y)),
                "n_positive": int(validation.y.sum()),
            },
            "ece_bins": BINS,
            "ece_max": ECE_MAX,
            "bootstrap": {"n_boot": N_BOOT, "seed": SEED, "paired": True},
            "bases": measured,
            "criteria": {
                "q1_raw_all_bases": all(m["q1_raw"]["met"] for m in measured.values()),
                "q2_global_all_bases": all(m["q2_global"]["met"] for m in measured.values()),
                "q3_local_by_base": {n: m["q3_local"].get("met") for n, m in measured.items()},
            },
        }
        save(report)
    for name, m in measured.items():
        q1, q2, q3 = m["q1_raw"], m["q2_global"], m["q3_local"]
        local = "—" if "skipped" in q3 else f"{q3['after']['ece']:.3f} ({q3['met']})"
        print(f"{name} : ECE brute {q1['ece']:.3f}, globale {q2['after']['ece']:.3f}, locale {local}")
    print("critères :", report["criteria"])


if __name__ == "__main__":
    main()
