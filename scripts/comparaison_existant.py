#!/usr/bin/env python3
"""Dépistage servi mesuré sur le critère des systèmes commerciaux : rétinopathie à adresser, par patient.

Plan `docs/plans/comparaison_existant.md` (exploratoire, 18 décembre 2026) : bases déjà lues, seuils
servis inchangés, aucun réglage. Scores de Messidor-2, DeepDRiD et FDR26 lus dans les fichiers locaux
`results/confirmation_*.npz` ; Jichi recalculé depuis ses représentations, mêmes photos que le 17 décembre.

    python scripts/comparaison_existant.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.brset import bootstrap  # noqa: E402
from scripts.confirmation_external import CHECKPOINTS, SCREENING_HEAD, SCREENING_THRESHOLDS, embeddings  # noqa: E402
from scripts.confirmation_fdr26 import near_duplicates  # noqa: E402
from scripts.jichi import IMAGES, SIZES, image_table, read_grades  # noqa: E402
from src.eval.provenance import json_safe, run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.patient_decision import load_patient_rule  # noqa: E402
from src.pipeline.served_head import load_served_head  # noqa: E402

PLAN = "docs/plans/comparaison_existant.md"
RESULT = Path("results/comparaison_existant.json")
REFERABLE = 2  # stade à partir duquel un patient est « à adresser »
CHECK = Path("results/doublons_confirmations_retine.json")  # chiffres par image publiés, contrôle des archives
# Repères bibliographiques, pas un classement : autres populations, références et protocoles.
PUBLISHED = {
    "IDx-DR (Abràmoff 2018)": {"unit": "patient", "sensitivity": 0.872, "specificity": 0.907},
    "EyeArt (Ipp 2021, tableau 2, sans dilatation)": {
        "unit": "œil",
        "sensitivity": 0.955,
        "sensitivity_counts": [273, 286],
        "specificity": 0.850,
        "specificity_counts": [1054, 1240],
        "specificity_enrichment_corrected": 0.877,
    },
    "Medios (Natarajan 2019)": {"unit": "patient", "sensitivity": 1.0, "specificity": 0.884},
}


def patients(table: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par patient. `table` : group, eye (ou None), p, grade.

    score_any : maximum des images (règle A) ; score_eyes : moyenne par œil puis maximum (règle B).
    """
    frame = table.assign(eye=table["eye"].fillna(table.index.to_series().astype(str)))
    eyes = frame.groupby(["group", "eye"]).agg(p_mean=("p", "mean"), p_max=("p", "max"), grade=("grade", "max"))
    return eyes.groupby(level="group").agg(
        score_any=("p_max", "max"), score_eyes=("p_mean", "max"), grade=("grade", "max")
    )


def measure(grade: np.ndarray, decided: np.ndarray) -> dict[str, float]:
    def mean(values):
        return float(values.mean()) if values.size else float("nan")

    referable, sick = grade >= REFERABLE, grade >= 1
    return {
        "sensitivity_referable": mean(decided[referable]),
        "specificity_not_referable": mean(~decided[~referable]),
        "specificity_no_retinopathy": mean(~decided[~sick]),
        "referred_per_100": 100 * mean(decided),
    }


def denominators(grade: np.ndarray) -> dict[str, int]:
    return {
        "all": len(grade),
        "referable": int((grade >= REFERABLE).sum()),
        "not_referable": int((grade < REFERABLE).sum()),
        "without_retinopathy": int((grade == 0).sum()),
    }


def intervals(n, point, sample):
    """Signaler les tirages sans cas éligible sans les assimiler à des zéros."""
    valid = dict.fromkeys(point, 0)

    def draw(indices):
        values = sample(indices)
        for key, value in values.items():
            valid[key] += int(np.isfinite(value))
        return values

    ci = bootstrap(n, draw)
    return {
        k: {"value": v if np.isfinite(v) else None, "ci95": ci[k] if valid[k] else None, "valid_draws": valid[k]}
        for k, v in point.items()
    }


def evaluate(people: pd.DataFrame, rules: dict[str, tuple[str, float]]) -> dict:
    grade = people["grade"].to_numpy()
    out: dict = {"patients": denominators(grade)}
    for name, (column, threshold) in rules.items():
        decided = people[column].to_numpy() >= threshold
        point = measure(grade, decided)
        out[name] = intervals(len(grade), point, lambda i, d=decided: measure(grade[i], d[i]))
    return out


def eyes_of(table: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par œil : maximum des images (règle A par œil), stade maximal, patient."""
    return table.groupby(["group", "eye"]).agg(p_max=("p", "max"), grade=("grade", "max")).reset_index()


def evaluate_eyes(eyes: pd.DataFrame, threshold: float) -> dict:
    """Par œil, règle A ; bootstrap sur les patients (les deux yeux d'un patient tirés ensemble)."""
    grade, decided = eyes["grade"].to_numpy(), eyes["p_max"].to_numpy() >= threshold
    members = list(eyes.groupby("group").indices.values())
    point = measure(grade, decided)

    def resampled(i: np.ndarray) -> dict[str, float]:
        rows = np.concatenate([members[j] for j in i])
        return measure(grade[rows], decided[rows])

    return {"eyes": denominators(grade), **intervals(len(members), point, resampled)}


def check_snapshot(path: Path, base: str, threshold: float) -> str:
    """Avant toute mesure : l'archive redonne exactement les chiffres par image publiés à ce seuil."""
    published = json.loads(CHECK.read_text(encoding="utf-8"))
    if abs(published["threshold"] - threshold) > 1e-12:
        raise ValueError(f"seuil publié {published['threshold']} différent du seuil servi {threshold}")
    reference = published["bases"][base]["all_images"]
    with np.load(path) as d:
        p, grade = d["p_dr_screening"].astype(np.float64), d["grade"]
    if not np.all(np.isfinite(p)) or len(p) != reference["images"]:
        raise ValueError(f"{path} : scores non finis ou effectif différent du publié")
    decided, sick = p >= threshold, grade >= 1
    found = {"sensitivity": decided[sick].mean(), "specificity": (~decided[~sick]).mean()}
    if any(abs(found[k] - reference[k]) > 1e-12 for k in found):
        raise ValueError(f"{path} : ne redonne pas les chiffres publiés ({found})")
    return file_fingerprint(path)


def snapshot(path: Path, with_eye: str | None) -> pd.DataFrame:
    """Scores enregistrés d'une base ; `with_eye` : comment lire l'œil dans la clé, ou None."""
    d = np.load(path)
    keys = pd.Series(d["keys"].astype(str))
    if with_eye == "deepdrid":  # « deepdrid/<split>/<patient>_<l|r><n> »
        eye = keys.str.rsplit("/", n=1).str[1].str.split("_").str[1].str[0]
        if not set(eye) <= {"l", "r"}:
            raise ValueError("œil DeepDRiD illisible")
    elif with_eye == "key":  # Messidor-2 : une image par œil, la clé est l'œil
        eye = keys
    else:
        eye = pd.Series([None] * len(keys), dtype=object)
    return pd.DataFrame({"group": d["groups"].astype(str), "eye": eye, "p": d["p_dr_screening"], "grade": d["grade"]})


def jichi(root: Path, embeddings_dir: Path, served) -> pd.DataFrame:
    """Mêmes photos que le passage du 17 décembre : première photo de chaque œil, quasi-doublons retirés."""
    table = image_table(root)
    X = embeddings(table, "green", embeddings_dir / f"jichi_crop-mask_{SIZES['green']}_green.npz")
    keep = np.setdiff1d(np.arange(len(table)), near_duplicates(X, embeddings_dir))
    table = read_grades(root, table.iloc[keep])
    p = served.probabilities(X[keep])[:, 0]
    return pd.DataFrame(
        {"group": table["group"].to_numpy(), "eye": table["eye"].to_numpy(), "p": p, "grade": table["grade"].to_numpy()}
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jichi-root", type=Path, default=Path("data/raw/jichi"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    image_threshold = served.thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"]
    patient_threshold = load_patient_rule(SCREENING_HEAD, SCREENING_THRESHOLDS).threshold
    with_eyes = {"A": ("score_any", image_threshold), "B": ("score_eyes", patient_threshold)}
    # Tout ce qui peut échouer sans rien mesurer est fait avant de réserver le passage.
    archives = {name: Path(f"results/confirmation_{name}.npz") for name in ("messidor2", "deepdrid", "fdr26")}
    fingerprints = {name: check_snapshot(path, name, image_threshold) for name, path in archives.items()}
    sources = {
        "messidor2": (snapshot(archives["messidor2"], "key"), with_eyes),
        "deepdrid": (snapshot(archives["deepdrid"], "deepdrid"), with_eyes),
        "fdr26": (snapshot(archives["fdr26"], None), {"A": with_eyes["A"]}),
        "jichi": (jichi(args.jichi_root, args.embeddings, served), with_eyes),
    }
    with single_run(RESULT) as save:
        bases = {name: evaluate(patients(table), rules) for name, (table, rules) in sources.items()}
        for name in ("messidor2", "deepdrid", "jichi"):
            bases[name]["A_per_eye"] = evaluate_eyes(eyes_of(sources[name][0]), image_threshold)
        save(
            json_safe(
                {
                    "plan": f"{PLAN} (exploratoire)",
                    "run": run_info(),
                    "served_head": served.identity,
                    "thresholds": {"A_image": image_threshold, "B_patient": patient_threshold},
                    "referable_from_stage": REFERABLE,
                    "bootstrap": {"unit": "patient", "n_boot": 1000, "seed": 42},
                    "score_archives_sha256_16": fingerprints,
                    "jichi_labels_sha256_16": file_fingerprint(args.jichi_root / IMAGES / "list.csv"),
                    "published_commercial_systems": PUBLISHED,
                    "bases": bases,
                }
            )
        )
    for name, base in bases.items():
        for rule in ("A", "B"):
            if rule in base:
                m = base[rule]
                print(
                    f"{name:10s} {rule} : sens. à adresser {m['sensitivity_referable']['value']:.3f}, "
                    f"spéc. {m['specificity_not_referable']['value']:.3f}, "
                    f"adressés/100 {m['referred_per_100']['value']:.1f}"
                )


if __name__ == "__main__":
    main()
