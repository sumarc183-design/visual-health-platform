"""Apprend le recalage du dépistage sur un site (probabilité et seuil), à partir de ses patients annotés.

Exemples dans docs/guide/prediction.md. Conserver les fichiers hors du dépôt.

Sur les patients annotés du site, apprendre la probabilité et proposer un seuil à partir
de 100 images. Seule une validation sur des patients distincts avec des objectifs explicites
peut activer ce seuil. Les analyses de recherche restent propres au site et à l’appareil.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.site_calibration import (  # noqa: E402
    ADVISED_PATIENTS,
    ADVISED_THRESHOLD_IMAGES,
    FINDING,
    MIN_PATIENTS,
    MIN_THRESHOLD_IMAGES,
    SCHEMA,
    THRESHOLD_TARGET,
    SiteCalibration,
    check_params,
    fit,
    site_threshold,
)

EXPORT_SCHEMA = "visual-health/predictions-v3"


def matched(predictions: dict, labels: pd.DataFrame) -> pd.DataFrame:
    """Probabilité, étiquette et patient de chaque image utilisable, appariées par empreinte ou chemin.

    Refus (audit du 24 déc. 2026, soir) : patient absent ou vide, probabilité non finie ou hors de [0, 1],
    même contenu d'image sous deux noms. Identifiants comparés sans les espaces autour."""
    key = "image_sha256" if "image_sha256" in labels.columns else "image"
    if key not in labels.columns or not {"patient", "dr"} <= set(labels.columns):
        raise SystemExit("étiquettes : colonnes `image` ou `image_sha256`, `patient` et `dr` attendues")
    labels = labels.copy()
    for column in (key, "patient"):
        labels[column] = labels[column].astype("string").str.strip()
        blank = labels[column].isna() | (labels[column] == "")
        if blank.any():
            raise SystemExit(f"étiquettes : {int(blank.sum())} ligne(s) sans `{column}`")
    if labels[key].duplicated().any():
        raise SystemExit(f"étiquettes : une même image (`{key}`) apparaît deux fois")
    if not labels["dr"].isin([0, 1]).all():
        raise SystemExit("étiquettes : `dr` vaut 0 ou 1")
    rows = []
    for item in predictions["predictions"]:
        usable = not item.get("rejected") and "error" not in item and FINDING in item.get("findings", {})
        if (
            usable
            and item.get("quality", {}).get("usable", True)
            and (item.get("modality") is None or item["modality"].get("agrees") is True)
        ):
            p = item["findings"][FINDING]["probability"]
            if isinstance(p, bool) or not isinstance(p, int | float) or not 0 <= p <= 1:  # NaN échoue aussi
                raise SystemExit("export de predict.py : probabilité non finie ou hors de [0, 1]")
            digest = item.get("image_sha256")
            if not isinstance(digest, str) or not digest.strip() or not item.get(key):
                raise SystemExit("export de predict.py : empreinte ou chemin absent")
            rows.append({"key": str(item[key]).strip(), "content": digest.strip().lower(), "p": float(p)})
    if len({row["key"] for row in rows}) != len(rows):
        raise SystemExit(f"export de predict.py : une même image (`{key}`) apparaît deux fois, elle compterait double")
    contents = [row["content"] for row in rows]
    if None in contents or len(set(contents)) != len(contents):
        raise SystemExit("export de predict.py : empreinte absente ou même contenu sous deux noms (compterait double)")
    found = pd.DataFrame(rows, columns=["key", "p", "content"]).rename(columns={"key": key})
    table = found.merge(labels[[key, "patient", "dr"]], on=key, how="inner")
    print(
        f"Appariement : {len(table)} images ; {len(found) - len(table)} prédiction(s) utilisable(s) sans étiquette, "
        f"{len(labels) - len(table)} étiquette(s) sans prédiction utilisable"
    )
    return table


def read_batch(source, labels, *, activation):
    batch = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(batch, dict) or batch.get("schema") != EXPORT_SCHEMA:
        raise SystemExit(f"export de predict.py au schéma {EXPORT_SCHEMA} attendu")
    head = (batch.get("provenance") or {}).get("head_sha256")
    if not isinstance(head, str) or not head.strip():
        raise SystemExit("empreinte de tête absente")
    items = batch.get("predictions")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise SystemExit("liste de prédictions attendue")
    annotations = pd.read_csv(labels, dtype={"patient": str, "image_sha256": str, "image": str})
    table = matched(batch, annotations)
    patients = set(annotations.patient.str.strip())
    contents = set()
    if activation:
        # Contrôler aussi les images exclues avant de comparer les lots.
        key = "image_sha256" if "image_sha256" in annotations.columns else "image"
        names = set()
        for item in items:
            digest = item.get("image_sha256")
            if not isinstance(digest, str) or not digest.strip():
                raise SystemExit("empreinte absente, vérifier les images illisibles avant activation")
            contents.add(digest.strip().lower())
            names.add(str(item.get(key, "")).strip())
            if not item.get("rejected") and "error" not in item:
                quality = item.get("quality") or {}
                modality = item.get("modality") or {}
                if (
                    type(quality.get("usable")) is not bool
                    or type(modality.get("agrees")) is not bool
                    or modality.get("available") is False
                    or FINDING not in item.get("findings", {})
                ):
                    raise SystemExit("contrôles de qualité, de modalité et score DR requis avant activation")
        if len(contents) != len(items) or len(names) != len(items) or names != set(annotations[key].str.strip()):
            raise SystemExit("appariement incomplet ou doublon, vérifier les deux lots avant activation")
    return head, table, len(items), patients, contents


def counts(table):
    by_patient = table.groupby("patient")["dr"].max()
    return {"patients": len(by_patient), "patients_with_dr": int(by_patient.sum()), "images": len(table)}


def intervals(test, decided, draws=1000):
    """Rééchantillonner les patients entiers en conservant la mesure par image."""
    sick = test.dr.eq(1)
    groups = (
        pd.DataFrame(dict(patient=test.patient, positives=sick, tp=sick & decided, fp=~sick & decided, images=1))
        .groupby("patient")
        .sum()
        .to_numpy(dtype=np.int64)
    )
    rng = np.random.default_rng(42)
    values = []
    for _ in range(draws):
        pos, tp, fp, n = groups[rng.integers(len(groups), size=len(groups))].sum(axis=0)
        if 0 < pos < n:
            values.append((tp / pos, 1 - fp / (n - pos), fp / n, 100 * (pos - tp) / n))
    keys = ("sensitivity", "specificity", "false_alert_rate", "missed_per_100")
    bounds = np.quantile(values, [0.025, 0.975], axis=0).T.tolist() if values else [None] * len(keys)
    return {"unit": "patient", "draws": draws, "valid_draws": len(values), **dict(zip(keys, bounds, strict=True))}


def validate(args, head, train, threshold, patients, contents):
    other, test, total, other_patients, other_contents = read_batch(
        args.validation_predictions, args.validation_labels, activation=True
    )
    if other != head:
        raise SystemExit("validation avec une autre tête")
    if patients & other_patients or contents & other_contents:
        raise SystemExit("patient ou contenu commun entre réglage et validation")
    for group in (train, test):
        n = counts(group)
        if min(n["patients_with_dr"], n["patients"] - n["patients_with_dr"]) < args.min_par_classe:
            raise SystemExit("effectifs par classe insuffisants pour le seuil")
    sick = test.dr.eq(1)
    decided = test.p.ge(threshold)
    sens = float(decided[sick].mean())
    alerts = float((decided & ~sick).mean())
    if sens < args.sensibilite_min or alerts > args.fausses_alertes_max:
        raise SystemExit("objectifs de validation non atteints, recalage précédent conservé")
    return {
        **counts(test),
        "excluded_or_unmatched": total - len(test),
        "bootstrap_ci95": intervals(test, decided),
        "head_sha256": head,
        "threshold": threshold,
        "unit": "image",
        "min_per_class": args.min_par_classe,
        "min_sensitivity": args.sensibilite_min,
        "max_false_alert_rate": args.fausses_alertes_max,
        "sensitivity": sens,
        "false_alert_rate": alerts,
        "specificity": float((~decided[~sick]).mean()),
        "missed_per_100": 100 * float((~decided & sick).mean()),
        "predictions_sha256": file_fingerprint(args.validation_predictions),
        "labels_sha256": file_fingerprint(args.validation_labels),
    }


def save_checked(path, calibration, head):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        draft = Path(tmp) / "candidate.json"
        draft.write_text(
            json.dumps(calibration, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        SiteCalibration(draft, head)
        if path.exists():
            previous = SiteCalibration(path, head)
            if previous.site != calibration["site"]:
                raise SystemExit("site différent, choisir un autre fichier de sortie")
            if previous.threshold is not None and calibration["threshold"] is None:
                raise SystemExit("un candidat ne peut remplacer un seuil actif, choisir un autre fichier")
            backup = Path(tmp) / "previous.json"
            shutil.copyfile(path, backup)
            os.replace(backup, path.with_name(path.name + ".previous"))
        os.replace(draft, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True, help="Export de predict.py --dr-screening --out")
    parser.add_argument("--labels", type=Path, required=True, help="CSV : image ou image_sha256, patient, dr")
    parser.add_argument("--site", required=True, help="Nom du site et de ses appareils, écrit dans le fichier")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sans-seuil", action="store_true", help="Probabilité recalée seulement, seuil servi gardé")
    parser.add_argument("--validation-predictions", type=Path)
    parser.add_argument("--validation-labels", type=Path)
    parser.add_argument(
        "--min-par-classe", type=int, help="Minimum de patients distincts dans chaque classe des deux lots"
    )
    parser.add_argument(
        "--sensibilite-min", type=float, help="Minimum sur les images positives de validation, de 0 à 1"
    )
    parser.add_argument(
        "--fausses-alertes-max", type=float, help="Maximum sur toutes les images de validation, de 0 à 1"
    )
    args = parser.parse_args()
    args.site = args.site.strip()
    if not args.site:
        parser.error("site vide")
    options = [
        args.validation_predictions,
        args.validation_labels,
        args.min_par_classe,
        args.sensibilite_min,
        args.fausses_alertes_max,
    ]
    activate = any(v is not None for v in options)
    if activate and (
        args.sans_seuil
        or None in options
        or args.min_par_classe < 2
        or not 0 < args.sensibilite_min <= 1
        or not 0 <= args.fausses_alertes_max < 1
    ):
        parser.error("validation incomplète ou objectifs invalides (deux lots, minimum ≥ 2 par classe et deux taux)")
    outputs = {args.out.resolve(), args.out.with_name(args.out.name + ".previous").resolve()}
    if any(p.resolve() in outputs for p in (args.labels, args.predictions, *options[:2]) if p is not None):
        parser.error("sortie et entrées doivent être distinctes")
    head, table, total, all_patients, contents = read_batch(args.predictions, args.labels, activation=activate)
    patients = table["patient"].nunique()
    if patients < MIN_PATIENTS:
        raise SystemExit(f"{patients} patients appariés : au moins {MIN_PATIENTS} pour recaler")
    try:
        params = fit(table["dr"].to_numpy(), table["p"].to_numpy())
        check_params(params["a"], params["b"])
    except ValueError as error:
        raise SystemExit(f"recalage refusé : {error} ; vérifier l'appariement des étiquettes") from None
    threshold = None
    if not args.sans_seuil and len(table) >= MIN_THRESHOLD_IMAGES:
        try:
            threshold = site_threshold(table["dr"].to_numpy(), table["p"].to_numpy())
        except ValueError as error:
            raise SystemExit(f"seuil du site refusé : {error}") from None
    if activate and threshold is None:
        raise SystemExit("pas assez d’images de réglage pour activer un seuil")
    validation = validate(args, head, table, threshold, all_patients, contents) if activate else None
    calibration = {
        "schema": SCHEMA,
        "finding": FINDING,
        "site": args.site,
        "head_sha256": head,
        **params,
        "threshold": threshold if activate else None,
        "candidate_threshold": threshold,
        "validation": validation,
        "threshold_rule": None if threshold is None else f"sensibilité {THRESHOLD_TARGET:.2f} sur les images du site",
        "images": len(table),
        "excluded_or_unmatched": total - len(table),
        "patients": int(patients),
        "patients_with_dr": int(table.groupby("patient")["dr"].max().sum()),
        "predictions_sha256": file_fingerprint(args.predictions),
        "labels_sha256": file_fingerprint(args.labels),
        "date": date.today().isoformat(),
        "note": (
            "Probabilité affichée et décisions au seuil du site ; valable pour ce site et ses appareils."
            if activate
            else "Probabilité affichée seulement ; décisions au seuil servi ; valable pour ce site et ses appareils."
        ),
    }
    save_checked(args.out, calibration, head)
    if validation:
        print(
            f"Seuil actif sur validation séparée, sensibilité {validation['sensitivity']:.3f}, "
            f"{100 * validation['false_alert_rate']:.1f} fausses alertes pour 100 images"
        )
    elif threshold is not None:
        print("Seuil candidat inactif. Décisions au seuil du modèle.")
    print(f"Recalage appris sur {len(table)} images de {patients} patients : {args.out}")
    if patients < ADVISED_PATIENTS:
        print(f"⚠ Moins de {ADVISED_PATIENTS} patients : le recalage peut rester imprécis (mesuré sur Jichi).")
    if threshold is not None:
        decided = table["p"].to_numpy() >= threshold
        sick = table["dr"].to_numpy() == 1
        false_alerts = 100 * float((decided & ~sick).mean())
        print(
            f"Seuil proposé {threshold:.4g} : sensibilité {decided[sick].mean():.3f}, {false_alerts:.1f} fausses "
            "alertes pour 100 images, sur les images qui l'ont choisi (optimiste)."
        )
        if len(table) < ADVISED_THRESHOLD_IMAGES:
            print(f"⚠ Moins de {ADVISED_THRESHOLD_IMAGES} images : seuil moins stable (mesuré au Paraguay).")
    elif not args.sans_seuil:
        print(f"Moins de {MIN_THRESHOLD_IMAGES} images annotées : pas de seuil du site, décisions au seuil servi.")
    print("À vérifier sur d'autres patients du site avant de lire le score comme une probabilité.")


if __name__ == "__main__":
    main()
