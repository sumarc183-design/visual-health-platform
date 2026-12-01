#!/usr/bin/env python3
"""Tête glaucome sur le socle rétine (RETFound `crop-mask`), plan `docs/plans/glaucome.md`
(validé par le tuteur le 27 nov. 2026, avant tout calcul). CPU, passage unique.

Deux étapes, dans cet ordre :

1. `doublons` : quasi-doublons (cosinus >= 0,999, seuil du projet pour RETFound) dans AIROGS
   et entre AIROGS et chaque base de confirmation (ODIR, PAPILA), sur les embeddings
   seulement. Aucun score n'est calculé. Sortie : `results/glaucoma_duplicates.json`.
2. `calcul` : exige la sortie de l'étape 1. Tête linéaire (`fit_head`, graine 42) apprise
   sur 80 % d'AIROGS (découpage par groupe : image fusionnée avec ses quasi-doublons), seuil
   « sensibilité 0,90 » choisi sur les 20 % restants, puis appliqué tel quel à ODIR et à
   PAPILA (par œil). Les images liées à AIROGS par un quasi-doublon sont retirées de la
   confirmation.
   Sortie : `results/glaucoma_head.json` (totaux seulement) ; la tête est écrite dans
   `results/glaucoma_head.pt`, non versionné (licence CC BY-NC-ND d'AIROGS).

Étiquettes ODIR par œil, depuis les mots-clés de l'œil photographié : « glaucoma » ->
glaucome ; « suspected glaucoma » seul -> suspect ; aucune mention -> pas de glaucome.
Les suspects sont exclus de l'analyse principale et rapportés à part (précision 1 validée
par le tuteur le 27 nov.).

Critère principal (fixé) : borne basse de l'IC à 95 % de l'AUROC sur ODIR >= 0,80, bootstrap
par patient (1 000 tirages, graine 42). Secondaire : même règle sur PAPILA (diagnostic par
œil : sain, glaucome, suspect ; CC BY 4.0), sans conclure sous 30 glaucomes.

Exemple (PAPILA : dossier qui contient ClinicalData/ et FundusImages/) :
    python scripts/glaucoma_head.py doublons --airogs-root data/raw/airogs_lite \\
        --odir-root data/raw/odir --papila-root <PAPILA>
    python scripts/glaucoma_head.py calcul --airogs-root data/raw/airogs_lite \\
        --odir-root data/raw/odir --papila-root <PAPILA>
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.airogs_dataset import LABELS  # noqa: E402
from src.data.odir_dataset import PATIENT_ID_COLUMN  # noqa: E402
from src.data.papila_dataset import PAPILADataset  # noqa: E402
from src.eval.decision import choose_threshold, decision_metrics  # noqa: E402
from src.eval.duplicates import NEAR_DUPLICATE_COSINE, independent_groups, near_duplicate_pairs  # noqa: E402
from src.eval.metrics import auroc_ci, rate_ci  # noqa: E402
from src.eval.provenance import check_inputs_unchanged, input_fingerprints, run_info  # noqa: E402
from src.models.classifier_head import fit_head, sigmoid_scores  # noqa: E402
from src.models.embedding_cache import load_embeddings  # noqa: E402

SEED = 42
VAL_FRACTION = 0.20
TARGET_SENSITIVITY = 0.90
CRITERION_AUROC_LOW = 0.80
MIN_SECONDARY_GLAUCOMA = 30
PLAN = "docs/plans/glaucome.md, validé par le tuteur le 27 novembre 2026 avant tout calcul"
DUPLICATES = Path("results/glaucoma_duplicates.json")
RESULT = Path("results/glaucoma_head.json")
HEAD = Path("results/glaucoma_head.pt")


def eye_glaucoma(keywords: str) -> int:
    """1 glaucome, 0 aucune mention, -1 suspect seul (mots-clés d'un œil ODIR)."""
    parts = [k.strip() for k in str(keywords).replace("，", ",").lower().split(",")]
    if "glaucoma" in parts:
        return 1
    if any("glaucoma" in k for k in parts):
        return -1
    return 0


def odir_table(root: Path) -> pd.DataFrame:
    """Une ligne par image d'ODIR (full_df.csv) : clé, patient, étiquette glaucome de l'œil."""
    df = pd.read_csv(root / "full_df.csv")
    is_left = df["filename"].str.contains("_left")
    if (is_left == df["filename"].str.contains("_right")).any():
        raise ValueError("ODIR : latéralité ambiguë dans filename")
    keywords = df["Left-Diagnostic Keywords"].where(is_left, df["Right-Diagnostic Keywords"])
    return pd.DataFrame(
        {"key": df["filename"], "patient": df[PATIENT_ID_COLUMN].astype(str), "glaucoma": keywords.map(eye_glaucoma)}
    )


def papila_table(root: Path) -> pd.DataFrame:
    """Une ligne par œil de PAPILA : clé, patient, étiquette (1 glaucome, 0 sain, -1 suspect)."""
    ds = PAPILADataset(root)
    return pd.DataFrame({"key": ds.image_keys, "patient": ds.groups, "glaucoma": ds.df["label"].to_numpy()})


def airogs_table(root: Path) -> pd.DataFrame:
    df = pd.read_csv(root / "dev_labels.csv")
    return pd.DataFrame({"key": "airogs/" + df["aimi_id"], "id": df["aimi_id"], "glaucoma": df["class"].map(LABELS)})


def cross_pairs(X_a: np.ndarray, X_b: np.ndarray, threshold: float = NEAR_DUPLICATE_COSINE) -> list[tuple[int, int]]:
    """Paires (i dans A, j dans B) de cosinus >= seuil."""
    pairs = near_duplicate_pairs(np.concatenate([X_a, X_b]), threshold)
    n = len(X_a)
    return [(i, j - n) for i, j in pairs if i < n <= j]


def duplicates(X_air: np.ndarray, ids: list[str], externals: dict[str, np.ndarray]) -> dict:
    """Quasi-doublons dans AIROGS et entre AIROGS et chaque base de confirmation."""
    groups, within = independent_groups(X_air, ids)
    report = {
        "threshold_cosine": NEAR_DUPLICATE_COSINE,
        "airogs_images": len(ids),
        "airogs_near_duplicate_pairs": within,
        "airogs_independent_groups": len(set(groups)),
    }
    for name, X in externals.items():
        pairs = cross_pairs(X_air, X)
        report[f"airogs_{name}_pairs"] = len(pairs)
        report[f"{name}_images_linked"] = sorted({j for _, j in pairs})
    return report


def split(groups: list[str], seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=VAL_FRACTION, random_state=seed)
    return next(splitter.split(np.zeros(len(groups)), groups=groups))


def confirm(y: np.ndarray, p: np.ndarray, groups: list[str], threshold: float) -> dict:
    """AUROC (IC par patient, graine 42), sensibilité et spécificité au seuil, sans critère pour ces deux-là."""
    decided = p >= threshold
    m = decision_metrics(y, p, threshold)
    return {
        "n_eyes": int(len(y)),
        "n_glaucoma": int(y.sum()),
        "n_patients": len(set(groups)),
        **auroc_ci(y, p, groups, seed=SEED),
        "sensitivity": m["sensitivity"],
        "sensitivity_ci": rate_ci(y, decided, groups, positive=True, seed=SEED),
        "specificity": m["specificity"],
        "specificity_ci": rate_ci(y, decided, groups, positive=False, seed=SEED),
    }


def confirm_base(head, X: np.ndarray, table: pd.DataFrame, excluded: set[int], threshold: float) -> dict:
    """Analyse principale (suspects exclus) et suspects comptés comme glaucome, sans les images
    liées à AIROGS par un quasi-doublon."""
    p = sigmoid_scores(head, X)[:, 0]
    keep = ~np.isin(np.arange(len(table)), sorted(excluded))
    label = table["glaucoma"].to_numpy()
    groups = table["patient"].tolist()

    def subset(mask):
        members = [groups[i] for i in np.flatnonzero(mask)]
        return confirm((label[mask] != 0).astype(int), p[mask], members, threshold)

    return {
        "excluded_duplicates": len(excluded),
        "main": subset(keep & (label != -1)),
        "suspects_as_glaucoma": subset(keep),
    }


def run(X_air, y_air, groups_air, externals: dict) -> tuple[dict, torch.nn.Module]:
    """`externals` : nom -> (embeddings, table, images exclues) ; « odir » est obligatoire."""
    train, val = split(groups_air)
    head = fit_head(X_air[train], y_air[train, None].astype(np.float32), seed=SEED)
    p_val = sigmoid_scores(head, X_air[val])[:, 0]
    threshold = choose_threshold(y_air[val], p_val, "sensitivity", TARGET_SENSITIVITY)
    bases = {
        name: confirm_base(head, X, table, excluded, threshold) for name, (X, table, excluded) in externals.items()
    }
    main = bases["odir"]["main"]
    result = {
        "airogs": {
            "train": int(len(train)),
            "val": {
                "n": int(len(val)),
                "n_glaucoma": int(y_air[val].sum()),
                **auroc_ci(y_air[val], p_val, [groups_air[i] for i in val], seed=SEED),
            },
        },
        "threshold": float(threshold),
        **bases,
        "criterion": f"borne basse de l'IC à 95 % de l'AUROC sur ODIR >= {CRITERION_AUROC_LOW}",
        "criterion_met": bool(main["ci"][0] >= CRITERION_AUROC_LOW),
    }
    if "papila" in bases:
        secondary = bases["papila"]["main"]
        enough = secondary["n_glaucoma"] >= MIN_SECONDARY_GLAUCOMA
        result["secondary_criterion"] = f"même règle sur PAPILA, sans conclure sous {MIN_SECONDARY_GLAUCOMA} glaucomes"
        result["secondary_criterion_met"] = bool(secondary["ci"][0] >= CRITERION_AUROC_LOW) if enough else None
    return result, head


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["doublons", "calcul"])
    parser.add_argument("--airogs-root", type=Path, required=True)
    parser.add_argument("--odir-root", type=Path, required=True)
    parser.add_argument("--papila-root", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()

    air = airogs_table(args.airogs_root)
    tables = {"odir": odir_table(args.odir_root), "papila": papila_table(args.papila_root)}
    X_air = load_embeddings(args.embeddings, "airogs", air["key"].tolist())
    X_ext = {name: load_embeddings(args.embeddings, name, t["key"].tolist()) for name, t in tables.items()}
    inputs = input_fingerprints(
        {"airogs": air, "airogs_embeddings": X_air}
        | {name: t for name, t in tables.items()}
        | {f"{name}_embeddings": X for name, X in X_ext.items()}
    )
    stamp = {
        "plan": PLAN,
        "computed": datetime.now().isoformat(timespec="minutes"),
        "run": run_info(),
        "inputs": inputs,
    }

    if args.step == "doublons":
        if DUPLICATES.exists():
            raise FileExistsError(f"{DUPLICATES} existe déjà : passage unique")
        report = duplicates(X_air, air["id"].tolist(), X_ext)
        DUPLICATES.write_text(json.dumps({**stamp, **report}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print({k: v for k, v in report.items() if not k.endswith("_images_linked")})
        return

    if not DUPLICATES.exists():
        raise FileNotFoundError(f"{DUPLICATES} absent : lancer d'abord l'étape « doublons »")
    if RESULT.exists():
        raise FileExistsError(f"{RESULT} existe déjà : passage unique")
    report = json.loads(DUPLICATES.read_text(encoding="utf-8"))
    # Les indices de l'étape « doublons » ne valent que pour les mêmes entrées (audit du 1er déc.).
    check_inputs_unchanged(report.get("inputs"), inputs)
    externals = {name: (X_ext[name], tables[name], set(report[f"{name}_images_linked"])) for name in tables}
    groups_air, _ = independent_groups(X_air, air["id"].tolist())
    result, head = run(X_air, air["glaucoma"].to_numpy(), groups_air, externals)
    torch.save(head.state_dict(), HEAD)
    RESULT.write_text(json.dumps({**stamp, **result}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = ("threshold", "criterion_met", "secondary_criterion_met")
    print(json.dumps({**{k: result[k] for k in summary}, **{n: result[n]["main"] for n in tables}}, indent=2))


if __name__ == "__main__":
    main()
