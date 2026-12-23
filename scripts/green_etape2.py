#!/usr/bin/env python3
"""Plan `docs/plans/adaptation_green.md`, étape 2 (preuve) : G face à V et K1 sur MMRDR, jamais lue.

Ajout daté du 23 décembre au plan : MMRDR remplace BRSET. Photos couleur (CFP) seulement, toutes
celles qui ont un stade (« train » et « test » de la base : aucune ne sert à régler quoi que ce soit).
« Toute rétinopathie » = stade 1 à 4 sur l'échelle 0 à 4 du README. MMRDR ne donne pas d'identifiant
patient (colonnes `type, image, grade, lesion, lr`) : l'unité est l'image. Les images identiques octet
pour octet à une image d'une base déjà utilisée et présente sur ce PC sont retirées, et leur nombre
publié.

- Critère 1 : spécificité à sensibilité 0,90 (seuil lu sur MMRDR pour chacun), G − V ≥ +0,10 et borne
  basse > 0.
- Critère 2 : AUROC G − K1, borne basse > 0.
- Condition d'usage : au seuil de G choisi sur EyePACS, borne basse de la sensibilité ≥ 0,80.

IC à 95 % par bootstrap apparié sur les images (1 000 tirages, graine 42). Le script ne tourne que si
la règle de l'étape 1 est remplie, avec le même G. Calcul sur ce PC seulement ; il n'affiche et
n'écrit que des totaux ; images et scores restent hors du dépôt.

    python scripts/green_etape2.py --structure                 # colonnes et effectifs, aucun score
    python scripts/green_etape2.py --g-dir <dossier de G>      # passage unique
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.confirmation_external import (  # noqa: E402
    CHECKPOINTS,
    SCREENING_HEAD,
    SCREENING_THRESHOLDS,
    SIZES,
    embeddings,
    load_served_head,
)
from scripts.green_etape1 import K1_DIR, K1_FINGERPRINT, cached_scores, load_g  # noqa: E402
from scripts.green_etape1 import RESULT as STEP1  # noqa: E402
from scripts.tete_riche import at_sensitivity  # noqa: E402
from scripts.valeur_ajoutee import load_k1  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/adaptation_green.md, ajout daté du 23 décembre 2026 (MMRDR)"
RESULT = Path("results/green_etape2_mmrdr.json")
SEED, N_BOOT = 42, 1000
SPECIFICITY_GAIN = 0.10
USE_SENSITIVITY = 0.80
GRADES = (0, 1, 2, 3, 4)
# Bases de fond d'œil déjà utilisées et présentes sur ce PC (EyePACS et APTOS ne sont lues que sur Kaggle).
USED_BASES = (
    "airogs_lite", "chaksu", "ddr", "deepdrid", "fdr26", "hygd", "idrid_grading", "idrid_segmentation",
    "jichi", "messidor2", "odir", "papila", "rfmid", "tjdr",
)  # fmt: skip
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def read_table(root: Path) -> tuple[pd.DataFrame, dict]:
    """Photos couleur avec un stade valide ; `y` = toute rétinopathie. Exclusions comptées."""
    raw = pd.read_csv(root / "MMRDR-CFP" / "FP.csv")
    expected = {"type", "image", "grade", "lr"}
    if not expected <= set(raw.columns):
        raise ValueError(f"FP.csv : colonnes {sorted(raw.columns)}, attendu au moins {sorted(expected)}")
    grade = pd.to_numeric(raw["grade"], errors="coerce")
    valid = grade.isin(GRADES)
    names = raw["image"].astype(str).str.strip().str.split("/").str[-1]  # « img/tr000001.jpg »
    names = names.where(names.str.lower().str.endswith(".jpg"), names + ".jpg")
    table = pd.DataFrame({"key": names, "part": names.str[:2], "grade": grade})[valid]  # tr / ts
    table["path"] = [str(root / "MMRDR-CFP" / "img" / n) for n in table["key"]]
    exists = table["path"].map(lambda p: Path(p).is_file())
    if table["key"].duplicated().any():
        raise ValueError("FP.csv : une image figure deux fois")
    table = table[exists].reset_index(drop=True)
    table["grade"] = table["grade"].astype(int)
    table["y"] = (table["grade"] >= 1).astype(int)
    excluded = {"without_valid_grade": int((~valid).sum()), "file_missing": int((~exists).sum())}
    return table, excluded


def structure(table: pd.DataFrame, excluded: dict) -> dict:
    return {
        "images": len(table),
        "by_part": {str(k): int(v) for k, v in table["part"].value_counts().sort_index().items()},
        "by_grade": {str(g): int((table["grade"] == g).sum()) for g in GRADES},
        "any_dr": int(table["y"].sum()),
        "excluded": excluded,
    }


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def exact_duplicates(paths: list[str], raw_dir: Path, bases: tuple[str, ...] = USED_BASES) -> list[int]:
    """Indices des images identiques octet pour octet à une image d'une base déjà utilisée.

    Seuls les fichiers de même taille sont comparés, par MD5 puis octet par octet."""
    sizes: dict[int, list[Path]] = {}
    for base in bases:
        for f in (raw_dir / base).rglob("*"):
            if f.suffix.lower() in IMAGE_SUFFIXES and f.is_file():
                sizes.setdefault(f.stat().st_size, []).append(f)
    found = []
    for i, p in enumerate(paths):
        same_size = sizes.get(Path(p).stat().st_size, [])
        if same_size:
            h = md5(Path(p))
            if any(md5(o) == h and o.read_bytes() == Path(p).read_bytes() for o in same_size):
                found.append(i)
    return found


def measure(y: np.ndarray, p: dict[str, np.ndarray], g_threshold: float) -> dict[str, float]:
    """Mesures d'un tirage ; seuils à sensibilité 0,90 relus sur ce tirage, même méthode pour tous."""
    auroc = {k: float(roc_auc_score(y, v)) for k, v in p.items()}
    spec = {k: at_sensitivity(y, v)["specificity"] for k, v in p.items()}
    sick = y.astype(bool)
    return {
        **{f"auroc_{k}": v for k, v in auroc.items()},
        **{f"specificity_{k}": v for k, v in spec.items()},
        "auroc_G_minus_V": auroc["G"] - auroc["V"],
        "auroc_G_minus_K1": auroc["G"] - auroc["K1"],
        "specificity_G_minus_V": spec["G"] - spec["V"],
        "specificity_G_minus_K1": spec["G"] - spec["K1"],
        "sensitivity_G_at_eyepacs_threshold": float(np.mean(p["G"][sick] >= g_threshold)),
        "specificity_G_at_eyepacs_threshold": float(np.mean(p["G"][~sick] < g_threshold)),
    }


def paired_bootstrap(y: np.ndarray, p: dict[str, np.ndarray], g_threshold: float) -> dict[str, list[float]]:
    """Mêmes tirages d'images pour toutes les mesures, donc écarts appariés."""
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        draws.append(measure(y[i], {k: v[i] for k, v in p.items()}, g_threshold))
    frame = pd.DataFrame(draws)
    return {c: np.percentile(frame[c], [2.5, 97.5]).tolist() for c in frame}


def verdict(point: dict[str, float], ci: dict[str, list[float]]) -> dict:
    c1 = point["specificity_G_minus_V"] >= SPECIFICITY_GAIN and ci["specificity_G_minus_V"][0] > 0
    c2 = ci["auroc_G_minus_K1"][0] > 0
    use = ci["sensitivity_G_at_eyepacs_threshold"][0] >= USE_SENSITIVITY
    if c1 and c2:
        text = (
            "sur une base jamais lue, l'adaptation du modèle de fondation réduit les fausses alertes "
            "et classe mieux qu'un modèle classique appris sur les mêmes images"
        )
    elif c1:
        text = "l'adaptation réduit les fausses alertes ; pas de supériorité démontrée face au modèle classique"
    else:
        text = "pas de réduction démontrée des fausses alertes"
    return {
        "criterion_1_false_alerts": c1,
        "criterion_2_vs_classical": c2,
        "use_condition_eyepacs_threshold": use,
        "statement": text,
        "consequence": "G peut remplacer V après accord" if c1 else "V reste servi",
    }


def check_step1(g_fingerprint: str) -> None:
    if not STEP1.exists():
        raise SystemExit(f"{STEP1} absent : l'étape 1 doit être faite avant")
    step1 = json.loads(STEP1.read_text(encoding="utf-8"))
    if not step1.get("rule_met"):
        raise SystemExit("règle de l'étape 1 non remplie : G s'arrête là (plan)")
    if step1["g"]["fingerprint"] != g_fingerprint:
        raise SystemExit("G n'est pas celui de l'étape 1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--structure", action="store_true", help="colonnes et effectifs seulement, aucun score")
    mode.add_argument("--g-dir", type=Path, help="dossier de visual_health_g.zip extrait")
    parser.add_argument("--root", type=Path, default=Path("data/raw/mmrdr"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()
    table, excluded = read_table(args.root)
    if args.structure:
        print(json.dumps(structure(table, excluded), indent=1, ensure_ascii=False))
        return
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique")

    # Tout ce qui ne mesure rien est préparé et contrôlé avant la réservation.
    g, g_meta = load_g(args.g_dir)
    check_step1(g_meta["fingerprint"])
    if file_fingerprint(K1_DIR / "k1_convnext_tiny.pt") != K1_FINGERPRINT:
        raise ValueError("K1 n'est pas le modèle évalué sur Jichi")
    k1 = load_k1(K1_DIR)
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    removed = exact_duplicates(table["path"].tolist(), args.root.parent)
    kept = table.drop(index=removed).reset_index(drop=True)
    keys = kept["key"].to_numpy()
    X = embeddings(kept, "green", args.embeddings / f"mmrdr_crop-mask_{SIZES['green']}_green.npz")
    scores = {
        "V": served.probabilities(X)[:, 0].astype(np.float64),
        "K1": cached_scores("mmrdr", "k1", K1_FINGERPRINT, k1, keys, kept["path"]),
        "G": cached_scores("mmrdr", "g", g_meta["fingerprint"], g, keys, kept["path"]),
    }

    with single_run(RESULT) as save:
        y = kept["y"].to_numpy()
        point = measure(y, scores, g_meta["threshold"])
        ci = paired_bootstrap(y, scores, g_meta["threshold"])
        report = {
            "plan": PLAN,
            "status": "preuve : base jamais lue, passage unique",
            "dataset": "MMRDR (figshare 29423747), photos couleur, unité : image (pas d'identifiant patient)",
            "run": run_info(),
            "labels_fingerprint": file_fingerprint(args.root / "MMRDR-CFP" / "FP.csv"),
            "g": g_meta,
            "k1_fingerprint": K1_FINGERPRINT,
            "served_head": served.identity,
            "structure": structure(table, excluded),
            "removed_exact_duplicates_of_used_bases": len(removed),
            "evaluated": {"images": len(kept), "any_dr": int(y.sum())},
            "point": point,
            "ci95_paired_bootstrap": ci,
            "false_alerts_per_100_at_sensitivity_0_90": {
                k: at_sensitivity(y, v)["false_alerts_per_100"] for k, v in scores.items()
            },
            "verdict": verdict(point, ci),
        }
        save(report)
    print(json.dumps(report["verdict"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
