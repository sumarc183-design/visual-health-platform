"""Apprend le recalage des probabilités du dépistage sur un site, à partir de ses patients annotés.

    python predict.py --dr-screening images/*.jpg --out site/predictions.json
    python scripts/recaler_site.py --predictions site/predictions.json --labels site/etiquettes.csv \
        --site "Centre X, rétinographe Y" --out site/recalage.json
    python predict.py --dr-screening --site-calibration site/recalage.json nouvelles/*.jpg

`etiquettes.csv` : une ligne par image, colonnes `image` (chemin tel qu'écrit dans l'export de
`predict.py`) ou `image_sha256`, `patient` (identifiant, pseudonyme suffisant) et `dr` (1 : toute
rétinopathie, 0 : aucune). Les images refusées, non lues ou d'un autre type sont laissées de côté.

Au moins 50 patients, 200 conseillés (`src/pipeline/site_calibration.py`). Le recalage ne change que
la probabilité affichée, pas les décisions, et ne vaut que pour ce site et ses appareils. Aucune
image n'est lue ici : seulement l'export de `predict.py` et les étiquettes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.site_calibration import (  # noqa: E402
    ADVISED_PATIENTS,
    FINDING,
    MIN_PATIENTS,
    SCHEMA,
    SiteCalibration,
    check_params,
    fit,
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
        if usable and (item.get("modality") is None or item["modality"].get("agrees", True)):
            p = item["findings"][FINDING]["probability"]
            if isinstance(p, bool) or not isinstance(p, int | float) or not 0 <= p <= 1:  # NaN échoue aussi
                raise SystemExit("export de predict.py : probabilité non finie ou hors de [0, 1]")
            rows.append({"key": str(item[key]).strip(), "content": item.get("image_sha256"), "p": float(p)})
    if len({row["key"] for row in rows}) != len(rows):
        raise SystemExit(f"export de predict.py : une même image (`{key}`) apparaît deux fois, elle compterait double")
    contents = [row["content"] for row in rows]
    if None in contents or len(set(contents)) != len(contents):
        raise SystemExit("export de predict.py : empreinte absente ou même contenu sous deux noms (compterait double)")
    found = pd.DataFrame(rows, columns=["key", "p"]).rename(columns={"key": key})
    table = found.merge(labels[[key, "patient", "dr"]], on=key, how="inner")
    print(
        f"Appariement : {len(table)} images ; {len(found) - len(table)} prédiction(s) utilisable(s) sans étiquette, "
        f"{len(labels) - len(table)} étiquette(s) sans prédiction utilisable"
    )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True, help="Export de predict.py --dr-screening --out")
    parser.add_argument("--labels", type=Path, required=True, help="CSV : image ou image_sha256, patient, dr")
    parser.add_argument("--site", required=True, help="Nom du site et de ses appareils, écrit dans le fichier")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    if predictions.get("schema") != EXPORT_SCHEMA:
        raise SystemExit(f"export de predict.py au schéma {EXPORT_SCHEMA} attendu")
    head = predictions["provenance"]["head_sha256"]
    table = matched(predictions, pd.read_csv(args.labels, dtype={"patient": str}))
    patients = table["patient"].nunique()
    if patients < MIN_PATIENTS:
        raise SystemExit(f"{patients} patients appariés : au moins {MIN_PATIENTS} pour recaler")
    try:
        params = fit(table["dr"].to_numpy(), table["p"].to_numpy())
        check_params(params["a"], params["b"])
    except ValueError as error:
        raise SystemExit(f"recalage refusé : {error} ; vérifier l'appariement des étiquettes") from None
    calibration = {
        "schema": SCHEMA,
        "finding": FINDING,
        "site": args.site,
        "head_sha256": head,
        **params,
        "images": len(table),
        "patients": int(patients),
        "patients_with_dr": int(table.groupby("patient")["dr"].max().sum()),
        "predictions_sha256": file_fingerprint(args.predictions),
        "labels_sha256": file_fingerprint(args.labels),
        "date": date.today().isoformat(),
        "note": "Probabilité affichée seulement ; décisions inchangées ; valable pour ce site et ses appareils.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    draft = args.out.with_name(args.out.name + ".tmp")  # relu avant de remplacer un recalage existant
    draft.write_text(json.dumps(calibration, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    try:
        SiteCalibration(draft, head)
    except ValueError as error:
        draft.unlink()
        raise SystemExit(f"recalage refusé à la relecture : {error}") from None
    os.replace(draft, args.out)
    print(f"Recalage appris sur {len(table)} images de {patients} patients : {args.out}")
    if patients < ADVISED_PATIENTS:
        print(f"⚠ Moins de {ADVISED_PATIENTS} patients : le recalage peut rester imprécis (mesuré sur Jichi).")
    print("À vérifier sur d'autres patients du site avant de lire le score comme une probabilité.")


if __name__ == "__main__":
    main()
