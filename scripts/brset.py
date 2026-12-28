#!/usr/bin/env python3
"""Dépistage de la rétinopathie sur BRSET (Brésil) : généralisation, seuil et calibration locaux (CPU).

Plan `docs/plans/brset.md`, validé par Marc le 17 décembre 2026 avant tout accès aux données.
Le modèle et la tête servis ne changent pas. Trois verdicts : le dépistage servi tient-il, un seuil
réglé sur place réduit-il les fausses alertes, un recalage local rend-il le score lisible ?

Données sous accord PhysioNet : calcul sur ce PC seulement. Le script n'affiche et n'écrit que des
totaux ; un effectif de 1 à 9 est remplacé par « <10 » et les parts calculées sur moins de 10
observations ne sont pas données. Dans une répartition dont le total est publié, une case « <10 »
seule entraîne le masquage d'une deuxième case (« masqué »), pour qu'aucune soustraction ne la retrouve.

    python scripts/brset.py --structure                  # colonnes et effectifs, aucun score
    python scripts/brset.py --plan-valide 2026-12-17     # embeddings puis passage unique
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.adaptation_fdr26 import split_patients  # noqa: E402
from scripts.confirmation_external import (  # noqa: E402
    CHECKPOINTS,
    SCREENING_HEAD,
    SCREENING_THRESHOLDS,
    SIZES,
    embeddings,
)
from scripts.confirmation_fdr26 import near_duplicates  # noqa: E402
from scripts.dr_screening_patient import eye_table, patient_table  # noqa: E402
from scripts.recalibration_site import Platt, paired_ece_diff  # noqa: E402
from src.eval.decision import choose_threshold, expected_calibration_error  # noqa: E402
from src.eval.metrics import auroc_ci, rate_ci  # noqa: E402
from src.eval.provenance import json_safe, run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.patient_decision import load_patient_rule  # noqa: E402
from src.pipeline.served_head import load_served_head  # noqa: E402

PLAN = "docs/plans/brset.md"
PROPOSED = date(2026, 12, 17)
RESULT = Path("results/brset.json")
SEED, N_BOOT = 42, 1000
TARGET, LOW_TARGET, HIGH_SPECIFICITY = 0.90, 0.95, 0.90
MIN_SENSITIVITY, MAX_ECE, ECE_BINS = 0.80, 0.05, 15
MIN_POSITIVE_PATIENTS, MIN_CELL = 100, 10
SECONDARY = "masqué"  # case publiable cachée pour protéger une case de moins de 10
DRAW_SIZES, DRAWS = (50, 100, 200, 400), 200
AGE_BINS, AGE_LABELS = (0, 50, 65, 200), ("<50", "50-64", ">=65")

YES, NO = {"yes", "sim", "1", "1.0", "true"}, {"no", "nao", "não", "0", "0.0", "false"}
EYES = {"1": "D", "1.0": "D", "2": "G", "2.0": "G"}  # 1 œil droit, 2 œil gauche
# Le nom de certaines colonnes a changé entre les versions 1.0.0 et 1.0.2 de BRSET.
QUALITY = {
    "focus": ("focus",),
    "illumination": ("illumination", "illuminaton", "iluminaton", "ilumination"),
    "image_field": ("image_field",),
    "artifacts": ("artifacts",),
}
DISEASES = {"drusen": ("drusen", "drusens"), "amd": ("amd",), "macular_edema": ("macular_edema",)}


def find_column(frame: pd.DataFrame, names: tuple[str, ...]) -> str:
    found = [c for c in frame.columns if c.strip().lower() in names]
    if len(found) != 1:
        raise ValueError(f"colonne {names[0]} : {len(found)} trouvée(s), une seule attendue")
    return found[0]


def code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def read_labels(root: Path) -> tuple[pd.DataFrame, Path]:
    files = sorted(root.rglob("label*.csv"))
    if len(files) != 1:
        raise FileNotFoundError(f"{len(files)} fichier(s) d'étiquettes, un seul attendu")
    return pd.read_csv(files[0], dtype={"image_id": str, "patient_id": str}), files[0]


def flag(frame: pd.DataFrame, names: tuple[str, ...], present: str, absent: str) -> pd.Series:
    """Colonne à deux codes : vrai, faux, ou inconnu si la case est vide ; un code imprévu est une erreur."""
    column = find_column(frame, names)
    values = pd.to_numeric(frame[column], errors="coerce")
    if not (values.isin([float(present), float(absent)]) | frame[column].isna()).all():
        raise ValueError(f"colonne {names[0]} : code non prévu, lecture à adapter")
    out = (values == float(present)).astype("boolean")
    out[frame[column].isna().to_numpy()] = pd.NA  # inconnu : ni « oui » ni « non »
    return out


def diabetic_table(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Images des patients diabétiques, avec un stade et un œil ; tout code inconnu est une erreur."""
    if raw["image_id"].isna().any() or raw["image_id"].duplicated().any() or raw["patient_id"].isna().any():
        raise ValueError("image en double, ou image ou patient sans identifiant")
    diabetes = code(raw["diabetes"])
    known = diabetes.isin(YES | NO) | raw["diabetes"].isna()
    if not known.all():
        raise ValueError(f"{int((~known).sum())} valeur(s) de « diabetes » non prévue(s) : lecture à adapter")
    # Le diabète est un fait du patient : une image déclarée suffit pour ses deux yeux.
    patients = set(raw.loc[diabetes.isin(YES), "patient_id"])
    frame = raw[raw["patient_id"].isin(patients)]
    grade, eye = pd.to_numeric(frame["DR_ICDR"], errors="coerce"), code(frame["exam_eye"]).map(EYES)
    if not (grade.isin(range(5)) | frame["DR_ICDR"].isna()).all():
        raise ValueError("stade ICDR hors de 0 à 4")
    if not (eye.notna() | frame["exam_eye"].isna()).all():
        raise ValueError("code d'œil non prévu")
    age = pd.cut(pd.to_numeric(frame["patient_age"], errors="coerce"), AGE_BINS, right=False, labels=AGE_LABELS)
    out = pd.DataFrame(
        {
            "image_id": frame["image_id"],
            "key": "brset/" + frame["image_id"],
            "group": "brset/" + frame["patient_id"],
            "eye": eye,
            "grade": grade,
            "camera": code(frame["camera"]),
            "sex": code(frame["patient_sex"]),
            "age": age.astype(object).fillna("inconnu"),
            **{name: flag(frame, names, "2", "1") for name, names in QUALITY.items()},  # 1 normal, 2 anormal
            **{name: flag(frame, names, "1", "0") for name, names in DISEASES.items()},  # 1 présent, 0 absent
        }
    )
    usable = grade.notna() & eye.notna()
    excluded = {
        "images_of_other_patients": int(len(raw) - len(frame)),
        "images_without_grade_or_eye": int((~usable).sum()),
        "images_with_unknown_diabetes": int(raw["diabetes"].isna().sum()),
    }
    return out[usable].astype({"grade": int}).reset_index(drop=True), excluded


def add_paths(table: pd.DataFrame, root: Path) -> pd.DataFrame:
    images = {p.stem: str(p) for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    missing = int((~table["image_id"].isin(images)).sum())
    if missing:
        raise FileNotFoundError(f"{missing} image(s) annotée(s) absente(s) du dossier")
    return table.assign(path=table["image_id"].map(images))


def count(n: int) -> int | str:
    """Effectif publiable : de 1 à 9, il est remplacé."""
    return f"<{MIN_CELL}" if 0 < n < MIN_CELL else int(n)


def publishable(value: float) -> float | str:
    """Effectif résumé (quantile de tirages) : de 0 exclu à 10 exclu, il est remplacé."""
    return f"<{MIN_CELL}" if 0 < value < MIN_CELL else value


def masked(counts: dict[str, int]) -> dict[str, int | str]:
    """Cases d'une partition dont le total est publié : si une seule case est remplacée, la plus petite
    autre case non nulle l'est aussi, pour qu'aucune soustraction du total ne la retrouve."""
    out = {k: count(v) for k, v in counts.items()}
    hidden = [k for k, v in out.items() if isinstance(v, str)]
    others = [k for k, v in counts.items() if k not in hidden and v > 0]
    if len(hidden) == 1 and others:
        out[min(others, key=lambda k: counts[k])] = SECONDARY
    return out


def structure(table: pd.DataFrame, excluded: dict) -> dict:
    patients = table.groupby("group").agg(grade=("grade", "max"), eyes=("eye", "nunique"), images=("eye", "size"))
    return {
        "excluded": {k: count(v) for k, v in excluded.items()},
        "images": count(len(table)),
        "patients": count(len(patients)),
        "images_per_grade": masked({str(g): int((table["grade"] == g).sum()) for g in range(5)}),
        "patients_per_worst_grade": masked({str(g): int((patients["grade"] == g).sum()) for g in range(5)}),
        "patients_with_one_eye": count(int((patients["eyes"] == 1).sum())),
        "patients_with_several_images_per_eye": count(int((patients["images"] > patients["eyes"]).sum())),
        "images_per_camera": masked({str(k): int(v) for k, v in table["camera"].value_counts().items()}),
    }


def share(values: np.ndarray) -> float | None:
    """Part publiée seulement à partir de 10 observations."""
    return round(float(np.mean(values)), 4) if len(values) >= MIN_CELL else None


def mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else float("nan")


def bootstrap(n: int, measure: Callable[[np.ndarray], dict[str, float]]) -> dict[str, list[float]]:
    """IC à 95 % de chaque mesure ; mêmes tirages de patients pour toutes, donc écarts appariés."""
    rng = np.random.default_rng(SEED)
    draws = pd.DataFrame([measure(rng.integers(0, n, n)) for _ in range(N_BOOT)])
    return {
        c: np.nanpercentile(draws[c], [2.5, 97.5]).tolist() if draws[c].notna().any() else [float("nan")] * 2
        for c in draws
    }


# --- 1. Dépistage servi, par image ------------------------------------------------------------


def served_screening(table: pd.DataFrame, p: np.ndarray, threshold: float) -> dict:
    grade, groups = table["grade"].to_numpy(), list(table["group"])
    y, decided = (grade >= 1).astype(int), p >= threshold
    return {
        "images": len(y),
        "patients": int(table["group"].nunique()),
        "images_with_retinopathy": count(int(y.sum())),
        "sensitivity": share(decided[y == 1]),
        "sensitivity_ci": rate_ci(y, decided, groups, True, SEED),
        "specificity": share(~decided[y == 0]),
        "specificity_ci": rate_ci(y, decided, groups, False, SEED),
        "referable_sensitivity": share(decided[grade >= 2]),
        "ppv": share(y[decided] == 1),
        "npv": share(y[~decided] == 0),
        "auroc": auroc_ci(y, p, groups, SEED),
        "auroc_referable": auroc_ci((grade >= 2).astype(int), p, groups, SEED),
    }


# --- 2. Fausses alertes, par patient ----------------------------------------------------------


def patients_of(table: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    """Une ligne par patient : `score_mean` (moyenne par œil, puis maximum), `score_max`, stade maximal."""
    eyes = eye_table(table["group"].to_numpy(), table["eye"].to_numpy(), p, table["grade"].to_numpy())
    return patient_table(eyes)


def referral(grade: np.ndarray, decided: np.ndarray) -> dict:
    """Ce que voit un programme de dépistage : alertes et cas ratés, aussi pour 100 examens."""
    sick, referable = grade >= 1, grade >= 2
    return {
        "sensitivity": share(decided[sick]),
        "specificity": share(~decided[~sick]),
        "referable_sensitivity": share(decided[referable]),
        "per_100_exams": {
            "referred": round(100 * mean(decided), 1),
            "false_alerts": round(100 * mean(decided & ~sick), 1),
            "missed": round(100 * mean(~decided & sick), 1),
            "missed_referable": round(100 * mean(~decided & referable), 1),
        },
    }


def local_threshold(patients: pd.DataFrame, target: float = TARGET, stage: int = 1) -> float:
    y = (patients["grade"].to_numpy() >= stage).astype(int)
    return choose_threshold(y, patients["score_mean"].to_numpy(), "sensitivity", target)


def compare_rules(tune: pd.DataFrame, test: pd.DataFrame, image_threshold: float, patient_threshold: float) -> dict:
    grade = test["grade"].to_numpy()
    sick = grade >= 1
    thresholds = {"A": image_threshold, "B": patient_threshold, "C": local_threshold(tune)}
    decided = {
        rule: test["score_max" if rule == "A" else "score_mean"].to_numpy() >= threshold
        for rule, threshold in thresholds.items()
    }

    def measure(i: np.ndarray) -> dict[str, float]:
        out = {}
        for rule, d in decided.items():
            out[f"sensitivity_{rule}"] = mean(d[i][sick[i]])
            out[f"specificity_{rule}"] = mean(~d[i][~sick[i]])
        out["specificity_C_minus_A"] = out["specificity_C"] - out["specificity_A"]
        out["sensitivity_C_minus_A"] = out["sensitivity_C"] - out["sensitivity_A"]
        return out

    point = measure(np.arange(len(test)))
    return {
        "thresholds": thresholds,
        "rules": {rule: referral(grade, d) for rule, d in decided.items()},
        "specificity_C_minus_A": point["specificity_C_minus_A"],
        "sensitivity_C_minus_A": point["sensitivity_C_minus_A"],
        "ci95": bootstrap(len(test), measure),
    }


# --- 3. Calibration, par image ----------------------------------------------------------------


def calibration(
    y: np.ndarray, p: np.ndarray, groups: np.ndarray, tune: np.ndarray, test: np.ndarray, camera: np.ndarray
) -> dict:
    platt = Platt(y[tune], p[tune])
    before, after = p[test], platt(p[test])
    by_camera = {}
    for name in np.unique(camera[test]):
        m = camera[test] == name
        enough = len(np.unique(groups[test][m])) >= MIN_CELL
        by_camera[str(name)] = expected_calibration_error(y[test][m], after[m], ECE_BINS) if enough else None
    return {
        "platt": {"a": platt.a, "b": platt.b},
        "ece_before": expected_calibration_error(y[test], before, ECE_BINS),
        "ece_after": expected_calibration_error(y[test], after, ECE_BINS),
        "ece_after_minus_before": paired_ece_diff(y[test], before, after, groups[test]),
        "ece_after_by_camera": by_camera,
    }


# --- Secondaires, sans verdict ----------------------------------------------------------------


def specificity_threshold(patients: pd.DataFrame, target: float = HIGH_SPECIFICITY) -> float:
    """Plus petit seuil observé qui laisse au moins `target` des patients sains en dessous."""
    healthy = patients.loc[patients["grade"] == 0, "score_mean"].to_numpy()
    candidates = np.unique(patients["score_mean"])
    for threshold in candidates:
        if mean(healthy < threshold) >= target:
            return float(threshold)
    return float(np.nextafter(candidates[-1], np.inf))


def three_levels(tune: pd.DataFrame, test: pd.DataFrame) -> dict:
    """« Pas de signe », « à revoir par un humain », « à adresser »."""
    low = local_threshold(tune, LOW_TARGET)
    high = max(low, specificity_threshold(tune))
    score, sick = test["score_mean"].to_numpy(), test["grade"].to_numpy() >= 1

    def measure(i: np.ndarray) -> dict[str, float]:
        s, k = score[i], sick[i]
        return {
            "healthy_referred_directly": mean(s[~k] >= high),
            "sick_without_sign": mean(s[k] < low),
            "to_review": mean((s >= low) & (s < high)),
            "referred_directly": mean(s >= high),
        }

    return {
        "thresholds": {"low": low, "high": high},
        "shares": measure(np.arange(len(test))),
        "ci95": bootstrap(len(test), measure),
    }


def refer_from_stage_2(tune: pd.DataFrame, test: pd.DataFrame) -> dict:
    threshold = local_threshold(tune, TARGET, stage=2)
    decided, grade = test["score_mean"].to_numpy() >= threshold, test["grade"].to_numpy()
    return {"threshold": threshold, **referral(grade, decided), "stage_1_not_referred": share(~decided[grade == 1])}


def sample_size(
    table: pd.DataFrame, p: np.ndarray, tune: np.ndarray, test: np.ndarray, test_patients: pd.DataFrame
) -> dict:
    """Seuil C et recalage refaits avec n patients tirés dans la moitié « réglage »."""
    rng = np.random.default_rng(SEED)
    y, groups = (table["grade"].to_numpy() >= 1).astype(int), table["group"].to_numpy()
    available = np.unique(groups[tune])
    tune_patients = patients_of(table[tune], p[tune]).set_index("patient")
    score, sick = test_patients["score_mean"].to_numpy(), test_patients["grade"].to_numpy() >= 1
    out: dict = {}
    for n in DRAW_SIZES:
        if n > len(available):
            out[str(n)] = {"skipped": "pas assez de patients dans la moitié « réglage »"}
            continue
        rows, skipped = [], 0
        for _ in range(DRAWS):
            chosen = rng.choice(available, n, replace=False)
            drawn, images = tune_patients.loc[chosen], np.isin(groups, chosen)
            positives = int((drawn["grade"] >= 1).sum())
            if positives == 0 or len(np.unique(y[images])) < 2:
                skipped += 1
                continue
            decided = score >= local_threshold(drawn)
            ece = expected_calibration_error(y[test], Platt(y[images], p[images])(p[test]), ECE_BINS)
            rows.append((positives, mean(decided[sick]), mean(~decided[~sick]), ece))
        if not rows:
            out[str(n)] = {"draws": 0, "skipped_draws": skipped}
            continue
        positives, sensitivity, specificity, ece = np.array(rows).T
        out[str(n)] = {
            "draws": len(rows),
            "skipped_draws": skipped,  # sans positif ou sans les deux classes d'images
            "positive_patients_per_draw": {
                q: publishable(float(np.quantile(positives, v)))
                for q, v in (("min", 0), ("q25", 0.25), ("q75", 0.75), ("max", 1))
            },
            "median_positive_patients": publishable(float(np.median(positives))),
            "median_sensitivity": float(np.median(sensitivity)),
            "share_sensitivity_at_least_0_80": float(np.mean(sensitivity >= MIN_SENSITIVITY)),
            "median_specificity": float(np.median(specificity)),
            "median_ece": float(np.median(ece)),
            "share_ece_at_most_0_05": float(np.mean(ece <= MAX_ECE)),
        }
    return out


def patient_flags(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Par patient : 1 si une photo montre le défaut, 0 si toutes disent non, -1 si rien ne le montre
    mais qu'une annotation manque."""
    present = table[columns].fillna(False).astype(bool).groupby(table["group"]).any()
    unknown = table[columns].isna().groupby(table["group"]).any()
    return present.astype(int).mask(~present & unknown, -1)


def false_alert_sources(table: pd.DataFrame, test: pd.DataFrame, threshold: float) -> dict:
    """Part des patients sains alertés (règle C) avec et sans chaque défaut ou autre maladie.

    « Sans » ne compte que les patients explicitement annotés sans le défaut ; les inconnus sont à part.
    """
    flags = patient_flags(table, [*QUALITY, *DISEASES])
    quality = flags[list(QUALITY)]
    flags["any_quality_issue"] = np.where((quality == 1).any(axis=1), 1, np.where((quality == -1).any(axis=1), -1, 0))
    healthy = test[test["grade"] == 0].set_index("patient")
    alerted, flags = healthy["score_mean"].to_numpy() >= threshold, flags.loc[healthy.index]
    return {
        name: {
            "patients_with": count(int((flags[name] == 1).sum())),
            "patients_unknown": count(int((flags[name] == -1).sum())),
            "alerted_with": share(alerted[(flags[name] == 1).to_numpy()]),
            "alerted_without": share(alerted[(flags[name] == 0).to_numpy()]),
            "alerted_unknown": share(alerted[(flags[name] == -1).to_numpy()]),
        }
        for name in flags
    }


def subgroups(table: pd.DataFrame, test: pd.DataFrame, image_threshold: float, threshold: float) -> dict:
    """Règles A et C par appareil, sexe et âge ; une part calculée sur moins de 10 patients est omise."""
    first = table.groupby("group")[["camera", "sex", "age"]].first().loc[test["patient"]]
    out: dict = {}
    for column in first:
        out[column] = {}
        sizes, positives = {}, {}
        for value in sorted(first[column].astype(str).unique()):
            part = test[(first[column].astype(str) == value).to_numpy()]
            sick = part["grade"].to_numpy() >= 1
            sizes[value], positives[value] = len(part), int(sick.sum())
            cell: dict = {}
            for rule, score, limit in (("A", "score_max", image_threshold), ("C", "score_mean", threshold)):
                decided = part[score].to_numpy() >= limit
                cell[rule] = {"sensitivity": share(decided[sick]), "specificity": share(~decided[~sick])}
            out[column][value] = cell
        shown_sizes, shown_positives = masked(sizes), masked(positives)
        for value in sizes:
            n, n_sick = shown_sizes[value], shown_positives[value]
            # Dans une case, total moins positifs donne les négatifs : un effectif de 1 à 9 parmi les
            # trois masque les deux nombres publiés (audit du 18 déc., cas 16 patients dont 13 positifs).
            if any(0 < v < MIN_CELL for v in (sizes[value], positives[value], sizes[value] - positives[value])):
                n = n if isinstance(n, str) else SECONDARY
                n_sick = n_sick if isinstance(n_sick, str) else SECONDARY
            out[column][value] = {"patients": n, "patients_with_retinopathy": n_sick, **out[column][value]}
    return out


# --- Assemblage ---------------------------------------------------------------------------------


def verdicts(main_result: dict, rules: dict, recalibration: dict, positive_patients: int) -> dict:
    enough = positive_patients >= MIN_POSITIVE_PATIENTS
    alerts = rules["ci95"]["specificity_C_minus_A"][0] > 0 and rules["ci95"]["sensitivity_C"][0] >= MIN_SENSITIVITY
    calibrated = recalibration["ece_after"] <= MAX_ECE and recalibration["ece_after_minus_before"]["ci"][1] < 0
    return {
        "1_served_screening": bool(main_result["sensitivity_ci"][0] >= MIN_SENSITIVITY),
        "2_false_alerts": bool(alerts) if enough else "descriptif",
        "3_calibration": bool(calibrated) if enough else "descriptif",
        "positive_patients_in_test": count(positive_patients),
    }


def analyse(table: pd.DataFrame, p: np.ndarray, image_threshold: float, patient_threshold: float) -> dict:
    """Toutes les mesures du plan ; `table` ne contient que les diabétiques, doublons retirés."""
    table = table.reset_index(drop=True)
    grade, groups = table["grade"].to_numpy(), table["group"].to_numpy()
    y = (grade >= 1).astype(int)
    tune, test = split_patients(groups, grade, SEED)
    tune_patients, test_patients = patients_of(table[tune], p[tune]), patients_of(table[test], p[test])
    main_result = served_screening(table, p, image_threshold)
    rules = compare_rules(tune_patients, test_patients, image_threshold, patient_threshold)
    recalibration = calibration(y, p, groups, tune, test, table["camera"].to_numpy())
    local = rules["thresholds"]["C"]
    return {
        "split": {"tune_patients": len(tune_patients), "test_patients": len(test_patients)},
        "1_served_screening": main_result,
        "2_false_alerts": rules,
        "3_calibration": recalibration,
        "verdicts": verdicts(main_result, rules, recalibration, int((test_patients["grade"] >= 1).sum())),
        "secondary": {
            "three_levels": three_levels(tune_patients, test_patients),
            "refer_from_stage_2": refer_from_stage_2(tune_patients, test_patients),
            "sample_size": sample_size(table, p, tune, test, test_patients),
            "false_alert_sources": false_alert_sources(table, test_patients, local),
            "subgroups": subgroups(table, test_patients, image_threshold, local),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--structure", action="store_true", help="colonnes et effectifs seulement, aucun score")
    mode.add_argument("--plan-valide", type=date.fromisoformat, help="date de validation du plan")
    parser.add_argument("--root", type=Path, default=Path("data/raw/brset"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()
    if args.plan_valide and args.plan_valide < PROPOSED:
        raise SystemExit(f"--plan-valide doit être >= {PROPOSED}")
    if args.plan_valide and RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")

    raw, labels = read_labels(args.root)
    if args.structure:
        print("colonnes :", ", ".join(raw.columns))
        for key, value in structure(*diabetic_table(raw)).items():
            print(f"{key} : {value}")
        return
    table, excluded = diabetic_table(raw)
    table = add_paths(table, args.root)
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    image_threshold = served.thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"]
    patient_threshold = load_patient_rule(SCREENING_HEAD, SCREENING_THRESHOLDS).threshold
    # Avant la réservation : une interruption du calcul des embeddings ne consomme pas le passage.
    X = embeddings(table, "green", args.embeddings / f"brset_crop-mask_{SIZES['green']}_green.npz")
    with single_run(RESULT) as save:
        removed = near_duplicates(X, args.embeddings)
        keep = np.setdiff1d(np.arange(len(table)), removed)
        p = served.probabilities(X[keep])[:, 0]
        report = {
            "plan": f"{PLAN}, validé par Marc le {args.plan_valide}",
            "dataset": "BRSET 1.0.2 (PhysioNet), patients diabétiques",
            "run": run_info(),
            "labels_fingerprint": file_fingerprint(labels),
            "served_head": served.identity,
            "structure": structure(table, excluded),
            "removed_near_duplicates_of_training": count(len(removed)),
            **analyse(table.iloc[keep], p, image_threshold, patient_threshold),
        }
        save(json_safe(report))
    print("verdicts :", report["verdicts"])
    print("pour 100 examens :", {k: v["per_100_exams"] for k, v in report["2_false_alerts"]["rules"].items()})


if __name__ == "__main__":
    main()
