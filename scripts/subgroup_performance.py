#!/usr/bin/env python3
"""Performances par sous-groupe (âge, sexe, teint de peau), sur les modèles déjà servis.

Plan : `docs/plans/sous_groupes_phototypes.md`, validé par le tuteur le 26 novembre 2026,
avant tout calcul. Passage unique, rien n'est réglé après lecture.

- Peau, tête servie P (PanDerm) : scores archivés sur le test ISIC 2019
  (`results/panderm_snapshot_isic2019_test.npz`) et sur MILK10k en dermoscopie
  (`results/panderm_snapshot_milk10k.npz`). Groupes : sexe, âge (≤ 40, 41-60, > 60),
  teint MILK10k (`skin_tone_class` 0-2, 3, 4-5 ; 0 = très foncé, 5 = très clair).
- Rétine, tête de la baseline ODIR (RETFound, `head_scores`, graine 42), test par patient :
  sexe, âge (≤ 50, 51-65, > 65).

Pour chaque groupe : écart « groupe - reste » ; IC à 95 % par bootstrap (1 000 tirages,
graine 42) sur les grappes de toute la base (image ISIC, lésion MILK10k, patient ODIR), le
groupe et le reste étant mesurés dans le même tirage. Écart signalé : IC excluant 0 et
|écart| > 0,03. Effectif insuffisant : moins de 30 positifs (mélanome) ; l'AUROC macro ne
garde que les classes avec au moins 30 positifs dans le groupe et au moins un dans le reste.

Sortie : `results/subgroup_performance.json` (totaux par groupe seulement).

Exemple :
    python scripts/subgroup_performance.py --isic-root data/raw/isic2019 \
        --milk-root data/raw/milk10k --odir-root data/raw/odir
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.provenance import run_info  # noqa: E402

PLAN = "docs/plans/sous_groupes_phototypes.md (validé par le tuteur le 26 nov. 2026)"
SEED = 42
N_BOOT = 1000
MIN_POSITIVES = 30
FLAG_GAP = 0.03
MEL = 0  # première colonne des cibles peau (ordre ISIC : MEL, NV, BCC, ...)


def age_groups(age: pd.Series, bounds: tuple[int, int]) -> pd.Series:
    low, high = bounds
    out = pd.Series("âge manquant", index=age.index, dtype=object)
    out[age <= low] = f"≤ {low} ans"
    out[(age > low) & (age <= high)] = f"{low + 1} à {high} ans"
    out[age > high] = f"> {high} ans"
    return out


def sex_groups(sex: pd.Series) -> pd.Series:
    s = sex.astype(str).str.lower()
    return s.map({"male": "homme", "female": "femme"}).fillna("sexe manquant")


def tone_groups(tone: pd.Series) -> pd.Series:
    out = pd.Series("teint manquant", index=tone.index, dtype=object)
    out[tone <= 2] = "teint 0-2 (plus foncé)"
    out[tone == 3] = "teint 3"
    out[tone >= 4] = "teint 4-5 (plus clair)"
    return out


def auroc(y: np.ndarray, p: np.ndarray, classes: list[int]) -> float:
    values = []
    for c in classes:
        if y[:, c].min() == y[:, c].max():
            return float("nan")
        values.append(roc_auc_score(y[:, c], p[:, c]))
    return float(np.mean(values))


def compare_group(
    y: np.ndarray, p: np.ndarray, in_group: np.ndarray, clusters: np.ndarray, classes: list[int], rng_seed: int
) -> dict:
    """Écart « groupe - reste » et IC par bootstrap des grappes de toute la base."""
    rest = ~in_group
    point_g, point_r = auroc(y[in_group], p[in_group], classes), auroc(y[rest], p[rest], classes)
    ids, inverse = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    rng = np.random.default_rng(rng_seed)
    diffs, skipped = [], 0
    for _ in range(N_BOOT):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        g, r = idx[in_group[idx]], idx[rest[idx]]
        d = auroc(y[g], p[g], classes) - auroc(y[r], p[r], classes)
        if np.isfinite(d):
            diffs.append(d)
        else:
            skipped += 1
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    diff = point_g - point_r
    return {
        "group": point_g,
        "rest": point_r,
        "diff": diff,
        "ci95": [float(lo), float(hi)],
        "flagged": bool((lo > 0 or hi < 0) and abs(diff) > FLAG_GAP),
        "bootstrap_skipped": skipped,
    }


def measure(y: np.ndarray, p: np.ndarray, labels: pd.Series, clusters: np.ndarray, class_names: list[str], mel: bool):
    """Toutes les mesures pour un découpage (une colonne de groupes)."""
    out = {}
    for name in sorted(labels.unique()):
        in_group = (labels == name).to_numpy()
        entry = {"images": int(in_group.sum())}
        positives = y[in_group].sum(axis=0)
        rest_pos = y[~in_group].sum(axis=0)
        kept = [c for c in range(y.shape[1]) if positives[c] >= MIN_POSITIVES and rest_pos[c] >= 1]
        if "manquant" in name:
            entry["note"] = "valeur manquante : rapporté sans conclusion"
        if kept:
            entry["auroc_macro"] = compare_group(y, p, in_group, clusters, kept, SEED)
            entry["auroc_macro"]["classes"] = [class_names[c] for c in kept]
        else:
            entry["auroc_macro"] = "effectif insuffisant"
        if mel:
            entry["melanoma_positives"] = int(positives[MEL])
            if positives[MEL] >= MIN_POSITIVES and rest_pos[MEL] >= 1:
                entry["auroc_melanoma"] = compare_group(y, p, in_group, clusters, [MEL], SEED)
            else:
                entry["auroc_melanoma"] = "effectif insuffisant"
        out[name] = entry
    return out


def skin_base(snapshot: Path, metadata: pd.DataFrame, splits: dict) -> dict:
    with np.load(snapshot, allow_pickle=False) as z:
        keys = [k.split("/", 1)[1] for k in z["keys"]]
        y, p, clusters = z["targets"].astype(int), z["scores_P"], z["groups"]
    meta = metadata.set_index("isic_id").loc[keys].reset_index()
    names = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
    whole = {"images": len(keys), "auroc_macro": auroc(y, p, list(range(8))), "auroc_melanoma": auroc(y, p, [MEL])}
    return {"whole": whole} | {
        split: measure(y, p, make(meta), clusters, names, mel=True) for split, make in splits.items()
    }


def odir_base(root: Path, embeddings: Path) -> dict:
    from scripts.baseline_generalist_retina import test_scores
    from scripts.robustness_checks import embeddings as retfound_embeddings
    from scripts.robustness_checks import load

    sets = {s: load("odir", root, s) for s in ("train", "test")}
    names = sets["train"].class_names
    y = {s: ds.df[names].to_numpy(np.float32) for s, ds in sets.items()}
    X = {s: retfound_embeddings(embeddings, "odir", "crop-mask", ds.image_keys) for s, ds in sets.items()}
    p = test_scores(X, y["train"])
    df, yt = sets["test"].df.reset_index(drop=True), y["test"].astype(int)
    clusters = np.asarray(sets["test"].groups)
    whole = {"images": len(df), "auroc_macro": auroc(yt, p, list(range(len(names))))}
    return {
        "whole": whole,
        "sex": measure(yt, p, sex_groups(df["Patient Sex"]), clusters, names, mel=False),
        "age": measure(yt, p, age_groups(df["Patient Age"], (50, 65)), clusters, names, mel=False),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isic-root", type=Path, required=True)
    parser.add_argument("--milk-root", type=Path, required=True)
    parser.add_argument("--odir-root", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--out", type=Path, default=Path("results/subgroup_performance.json"))
    args = parser.parse_args()

    isic_meta = pd.read_csv(args.isic_root / "ISIC_2019_Test_Metadata.csv").rename(columns={"image": "isic_id"})
    milk_meta = pd.read_csv(args.milk_root / "supplements" / "training_input.csv")
    milk_meta = milk_meta[milk_meta["image_type"] == "dermoscopic"]
    report = {
        "plan": PLAN,
        "run": run_info(),
        "rules": {
            "bootstrap": "grappes de toute la base (image ISIC, lésion MILK10k, patient ODIR), groupe et reste "
            "dans le même tirage",
            "n_boot": N_BOOT,
            "seed": SEED,
            "flag": f"IC excluant 0 et |écart| > {FLAG_GAP}",
            "min_positives": MIN_POSITIVES,
            "skin_tone_scale": "MILK10k skin_tone_class : 0 très foncé à 5 très clair (ISIC, MILK10k Benchmark)",
        },
        "isic2019_test": skin_base(
            Path("results/panderm_snapshot_isic2019_test.npz"),
            isic_meta,
            {"sex": lambda m: sex_groups(m["sex"]), "age": lambda m: age_groups(m["age_approx"], (40, 60))},
        ),
        "milk10k_dermoscopic": skin_base(
            Path("results/panderm_snapshot_milk10k.npz"),
            milk_meta,
            {
                "skin_tone": lambda m: tone_groups(m["skin_tone_class"]),
                "sex": lambda m: sex_groups(m["sex"]),
                "age": lambda m: age_groups(m["age_approx"], (40, 60)),
            },
        ),
        "odir_test": odir_base(args.odir_root, args.embeddings),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for base in ("isic2019_test", "milk10k_dermoscopic", "odir_test"):
        print(f"\n{base} : {report[base]['whole']}")
        for split, groups in report[base].items():
            if split == "whole":
                continue
            for name, e in groups.items():
                for m in ("auroc_melanoma", "auroc_macro"):
                    v = e.get(m)
                    if isinstance(v, dict):
                        flag = "  <- signalé" if v["flagged"] else ""
                        print(
                            f"  {split:9} {name:24} {m:15} {v['group']:.3f} vs {v['rest']:.3f} "
                            f"{v['diff']:+.3f} [{v['ci95'][0]:+.3f} ; {v['ci95'][1]:+.3f}]{flag}"
                        )
                    elif v is not None:
                        print(f"  {split:9} {name:24} {m:15} {v}")


if __name__ == "__main__":
    main()
