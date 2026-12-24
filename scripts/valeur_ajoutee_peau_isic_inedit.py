#!/usr/bin/env python3
"""Plan `docs/plans/valeur_ajoutee_peau_isic_inedit.md` : P contre KP1 sur des dermoscopies ISIC jamais lues.

Trois étapes, dans cet ordre :

1. `preparer` : métadonnées des collections 294, 469 et 482 par l'API ISIC, exclusions du plan
   (images, lésions et patients déjà vus sur ce PC ; non dermoscopiques ; diagnostic absent ou
   « Indeterminate »), téléchargement des images dans `data/raw/isic_inedit/` (hors dépôt).
2. `representations` : représentations PanDerm des images, en cache. Aucune étiquette ni aucun
   score n'est lu.
3. `rapport` : passage unique, refusé si le rapport existe déjà ou si KP1 n'est pas celui figé.
   Quasi-doublons d'ISIC 2019 (apprentissage) et d'ISIC 2020 retirés avant tout score. Écrit
   `results/valeur_ajoutee_peau_isic_inedit.json` (totaux seulement).

Critères, dans un ordre fixé : (1) fausses alertes pour 100 non-mélanomes à sensibilité 0,90,
P − KP1, borne haute < 0 ; (2) AUROC du mélanome P − KP1, borne basse > 0, lu seulement si (1)
est démontré. Bootstrap apparié, 1 000 tirages, graine 42, grappes = patient, sinon lésion, sinon
image.

    python scripts/valeur_ajoutee_peau_isic_inedit.py preparer
    python scripts/valeur_ajoutee_peau_isic_inedit.py representations --panderm third_party/panderm/panderm_large.pth
    python scripts/valeur_ajoutee_peau_isic_inedit.py rapport --kp1-dir embeddings/kp1
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dermatology_analysis import ImageList  # noqa: E402
from scripts.isic2020_external import near_duplicates  # noqa: E402
from scripts.modele_classique_peau import macro_auroc  # noqa: E402
from scripts.panderm_derm12345 import MEL, derm_targets  # noqa: E402
from scripts.panderm_external import preflight  # noqa: E402
from scripts.train_modality_router_v2 import Item, embed  # noqa: E402
from scripts.valeur_ajoutee_peau import FROZEN, P_HEAD, kp1_scores, load_kp1  # noqa: E402
from src.data.isic_dataset import CLASS_NAMES, SKIN_TRANSFORM  # noqa: E402
from src.eval.metrics import _auroc, _group_resamples, paired_bootstrap_diff  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.classifier_head import sigmoid_scores  # noqa: E402
from src.models.embedding_cache import KNOWN_CHECKPOINTS, EmbeddingCache, file_fingerprint, load_embeddings  # noqa: E402
from src.models.timm_backbones import PANDERM_IMAGE_SIZE, PanDermBackbone  # noqa: E402
from src.pipeline.served_head import load_served_head  # noqa: E402

API = "https://api.isic-archive.com/api/v2/images/search/?collections={c}&limit=1000"
COLLECTIONS = ("294", "469", "482")
RAW = Path("data/raw")
USED_BASES = ("isic2019", "isic2020", "derm12345", "milk10k", "slice3d", "pad_ufes20")
ROOT = RAW / "isic_inedit"
METADATA = ROOT / "metadata.csv"
CACHE = Path("embeddings/isic_inedit_panderm_large.npz")
ISIC2020_CACHE = Path("embeddings/isic2020_panderm_large.npz")
EMBEDDINGS_19 = Path("embeddings_derm")
REPORT = Path("results/valeur_ajoutee_peau_isic_inedit.json")
SCORES = Path("embeddings/isic_inedit_scores.npz")  # hors dépôt : scores P et KP1, écrits avant toute mesure
TARGET = 0.90
N_BOOT, SEED = 1000, 42

# --- Base ------------------------------------------------------------------------------------------


def fetch(collection: str) -> list[dict]:
    """Métadonnées d'une collection (pages de 1 000), sans image."""
    rows, url = [], API.format(c=collection)
    while url:
        with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (adresse fixe de l'API ISIC)
            page = json.load(r)
        for item in page["results"]:
            md, clinical = item["metadata"], item["metadata"].get("clinical", {})
            rows.append(
                {
                    "isic_id": item["isic_id"],
                    "collection": collection,
                    "image_type": md.get("acquisition", {}).get("image_type"),
                    "diagnosis_1": clinical.get("diagnosis_1"),
                    "diagnosis_3": clinical.get("diagnosis_3"),
                    "patient_id": clinical.get("patient_id"),
                    "lesion_id": clinical.get("lesion_id"),
                    "url": item["files"]["full"]["url"],
                    "size": item["files"]["full"]["size"],
                }
            )
        url = page.get("next")
    return rows


def used_identifiers(raw: Path, bases: tuple[str, ...] = USED_BASES) -> dict[str, set[str]]:
    """Identifiants d'image, de patient et de lésion cités dans les CSV des bases déjà utilisées."""
    found = {"image": set(), "patient": set(), "lesion": set()}
    patterns = {"image": r"ISIC_\d{7}", "patient": r"IP_\d{7}", "lesion": r"IL_\d{7}"}
    for base in bases:
        for f in sorted((raw / base).rglob("*.csv")):
            text = f.read_text(encoding="utf-8", errors="ignore")
            for kind, pattern in patterns.items():
                found[kind] |= set(re.findall(pattern, text))
    if not found["image"]:
        raise FileNotFoundError(f"aucune base déjà utilisée trouvée dans {raw}")
    return found


def select(rows: pd.DataFrame, used: dict[str, set[str]]) -> tuple[pd.DataFrame, dict]:
    """Réunion des collections, puis exclusions du plan, dans l'ordre. Rend la base et les effectifs."""
    merged = rows.groupby("isic_id", sort=True).agg(
        {**{c: "first" for c in rows.columns if c not in ("isic_id", "collection")}, "collection": ";".join}
    )
    df = merged.reset_index()
    counts = {"union": len(df)}
    df = df[~df["isic_id"].isin(used["image"])]
    counts["after_seen_images"] = len(df)
    seen = df["lesion_id"].isin(used["lesion"]) | df["patient_id"].isin(used["patient"])
    df = df[~seen]
    counts["after_seen_lesions_patients"] = len(df)
    ok = (df["image_type"] == "dermoscopic") & df["diagnosis_3"].notna() & (df["diagnosis_1"] != "Indeterminate")
    df = df[ok].reset_index(drop=True)
    counts["after_type_and_diagnosis"] = len(df)
    return df, counts


def clusters(df: pd.DataFrame) -> list[str]:
    """Grappe du bootstrap : patient s'il est connu, sinon lésion, sinon image."""
    return [
        p if isinstance(p, str) and p else (les if isinstance(les, str) and les else i)
        for p, les, i in zip(df["patient_id"], df["lesion_id"], df["isic_id"], strict=True)
    ]


def download(df: pd.DataFrame, folder: Path, workers: int = 8) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    def one(row) -> None:
        # La taille annoncée par l'API diffère parfois du fichier servi (24 déc.) : on vérifie que
        # l'image se décode, et on écrit sous un nom provisoire renommé à la fin.
        target = folder / f"{row.isic_id}.jpg"
        if target.exists():
            return
        for attempt in range(3):
            try:
                with urllib.request.urlopen(row.url, timeout=300) as r:  # noqa: S310 (adresses de l'API ISIC)
                    data = r.read()
                with Image.open(io.BytesIO(data)) as im:
                    im.verify()
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(5)
        partial = target.with_suffix(".part")
        partial.write_bytes(data)
        partial.replace(target)

    rows = list(df.itertuples())
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(one, rows), 1):
            if n % 1000 == 0:
                print(f"  {n}/{len(rows)} images", flush=True)


def prepare() -> None:
    rows = pd.DataFrame([r for c in COLLECTIONS for r in fetch(c)])
    df, counts = select(rows, used_identifiers(RAW))
    ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(METADATA, index=False)
    print(counts, f"{df['size'].sum() / 1e9:.1f} Go", flush=True)
    download(df, ROOT / "images")
    print(f"-> {METADATA} ({file_fingerprint(METADATA)})")


def items(df: pd.DataFrame) -> list[Item]:
    paths = [ROOT / "images" / f"{i}.jpg" for i in df["isic_id"]]
    return [
        Item(f"isic_inedit/{i}", i, lambda p=p: Image.open(p), lambda p=p: file_fingerprint(p))
        for i, p in zip(df["isic_id"], paths, strict=True)
    ]


def panderm_meta() -> dict:
    return {
        "checkpoint_sha256": KNOWN_CHECKPOINTS["panderm"],
        "image_size": PANDERM_IMAGE_SIZE,
        "transform": SKIN_TRANSFORM,
    }


def representations(args: argparse.Namespace) -> None:
    """Étape 2 : aucune étiquette, aucun score."""
    if file_fingerprint(args.panderm) != KNOWN_CHECKPOINTS["panderm"]:
        raise ValueError("poids PanDerm différents de ceux servis")
    df = pd.read_csv(METADATA, usecols=["isic_id"])
    backbone = PanDermBackbone(args.panderm)
    train19 = ImageList(args.isic_root, "train")
    P19 = load_embeddings(EMBEDDINGS_19, "isic2019", train19.keys, "panderm", preprocess="none")
    print("Contrôle préalable :", preflight(backbone, args.isic_root, P19, train19.keys), flush=True)
    embed(items(df), backbone, EmbeddingCache(CACHE, meta=panderm_meta()))


# --- Mesures ---------------------------------------------------------------------------------------


def false_alerts_at(y: np.ndarray, p: np.ndarray, target: float = TARGET) -> tuple[float, float]:
    """(sensibilité, fausses alertes pour 100 négatifs) au seuil le plus strict de sensibilité >= cible.

    Même seuil que `choose_threshold(y, p, "sensitivity", target)` : le k-ième score positif le plus
    haut, k = ceil(cible × positifs) ; écrit sans boucle pour les 1 000 tirages."""
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * len(pos) - 1e-12))
    threshold = pos[k - 1]
    decided = p >= threshold
    return float(decided[y == 1].mean()), 100 * float(decided[y == 0].mean())


def criteria(y: np.ndarray, p: np.ndarray, q: np.ndarray, groups: list[str]) -> dict:
    """Critères 1 et 2 du plan, P (p) contre KP1 (q), sur les mêmes tirages.

    Rend « non calculable » plutôt que de s'arrêter (audit du 24 déc., P1-2) : sans mélanome ou
    sans non-mélanome, ou sans tirage à deux classes, le rapport doit quand même s'écrire."""
    if not 0 < y.sum() < len(y):
        return {"computable": False, "reason": "une seule classe"}
    fa_p, fa_q = false_alerts_at(y, p)[1], false_alerts_at(y, q)[1]
    au_p, au_q = _auroc(y, p), _auroc(y, q)
    d_fa, d_au = [], []
    for idx in _group_resamples(groups, N_BOOT, SEED):
        yy = y[idx]
        if not 0 < yy.sum() < len(yy):
            continue
        d_fa.append(false_alerts_at(yy, p[idx])[1] - false_alerts_at(yy, q[idx])[1])
        d_au.append(_auroc(yy, p[idx]) - _auroc(yy, q[idx]))
    if not d_fa:
        return {"computable": False, "reason": "aucun tirage à deux classes"}
    ci = lambda d: [float(v) for v in np.percentile(d, [2.5, 97.5])]  # noqa: E731
    return {
        "computable": True,
        "false_alerts_per_100": {
            "P": round(fa_p, 1),
            "KP1": round(fa_q, 1),
            "sensitivity": {"P": false_alerts_at(y, p)[0], "KP1": false_alerts_at(y, q)[0]},
            "P_minus_KP1": {"diff": fa_p - fa_q, "ci": ci(d_fa)},
        },
        "melanoma_auroc": {"P": au_p, "KP1": au_q, "P_minus_KP1": {"diff": au_p - au_q, "ci": ci(d_au)}},
        "draws": len(d_fa),
    }


def verdict(c: dict) -> dict:
    """Lecture du tableau du plan, procédure séquentielle."""
    if not c["computable"]:
        return {"criterion_1": False, "criterion_2": False, "plan_line": "non calculable"}
    fa_low, fa_high = c["false_alerts_per_100"]["P_minus_KP1"]["ci"]
    one = fa_high < 0
    two = one and c["melanoma_auroc"]["P_minus_KP1"]["ci"][0] > 0
    if two:
        line = "1 et 2 démontrés"
    elif one:
        line = "1 seul démontré"
    elif fa_low > 0:
        line = "KP1 donne moins de fausses alertes que P"
    else:
        line = "1 non démontré : aucune valeur ajoutée démontrée"
    return {"criterion_1": one, "criterion_2": two, "plan_line": line}


def macro(y: np.ndarray, scores: dict[str, np.ndarray], groups: list[str]) -> dict:
    present = [c for i, c in enumerate(CLASS_NAMES) if 0 < y[:, i].sum() < len(y)]
    cols = [CLASS_NAMES.index(c) for c in present]
    diff = paired_bootstrap_diff(y[:, cols], scores["KP1"][:, cols], scores["P"][:, cols], present, groups, seed=SEED)
    return {
        "positives": {c: int(y[:, CLASS_NAMES.index(c)].sum()) for c in present},
        **{m: macro_auroc(y[:, cols], s[:, cols]) for m, s in scores.items()},
        "P_minus_KP1": diff["macro"],
    }


def finite(obj):
    """Valeurs non finies -> None, pour que le rapport s'écrive toujours."""
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [finite(v) for v in obj]
    if isinstance(obj, float | np.floating) and not np.isfinite(obj):
        return None
    return obj


def report(args: argparse.Namespace) -> None:
    """Étape 3 : passage unique."""
    if REPORT.exists():
        raise SystemExit(f"{REPORT} existe déjà : passage unique")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    if file_fingerprint(args.kp1_dir / "kp1_convnext_tiny.pt") != frozen["kp1_sha256"]:
        raise ValueError("poids de KP1 différents de ceux figés")
    start = time.time()
    df = pd.read_csv(METADATA, dtype=str)
    keys = [f"isic_inedit/{i}" for i in df["isic_id"]]
    cache = EmbeddingCache(CACHE, meta=panderm_meta())
    if cache.missing(keys):
        raise FileNotFoundError("représentations PanDerm incomplètes : lancer `representations`")
    X = cache.get(keys)

    train19 = ImageList(args.isic_root, "train")
    reference = [load_embeddings(EMBEDDINGS_19, "isic2019", train19.keys, "panderm", preprocess="none")]
    names20 = pd.read_csv(RAW / "isic2020" / "train.csv", usecols=["image_name"])["image_name"]
    reference.append(EmbeddingCache(ISIC2020_CACHE, meta=panderm_meta()).get([f"isic2020/{n}" for n in names20]))
    duplicate = near_duplicates(X, np.vstack(reference))
    keep = ~duplicate
    df, X = df[keep].reset_index(drop=True), X[keep]

    y_all, groups = derm_targets(df["diagnosis_3"]), clusters(df)
    head_p = load_served_head(P_HEAD, KNOWN_CHECKPOINTS["panderm"]).head
    if SCORES.exists():  # reprise après un arrêt : scores déjà calculés, à signaler dans le plan
        saved = np.load(SCORES, allow_pickle=False)
        if list(saved["isic_id"]) != list(df["isic_id"]):
            raise ValueError("scores enregistrés pour d'autres images")
        scores = {"P": saved["P"], "KP1": saved["KP1"]}
    else:
        print("Scores de KP1...", flush=True)
        scores = {
            "P": sigmoid_scores(head_p, X),
            "KP1": kp1_scores(load_kp1(args.kp1_dir), [ROOT / "images" / f"{i}.jpg" for i in df["isic_id"]]),
        }
        np.savez(SCORES, isic_id=df["isic_id"].to_numpy(str), **scores)
    y = y_all[:, MEL].astype(int)
    primary = criteria(y, scores["P"][:, MEL], scores["KP1"][:, MEL], groups)
    by_collection = {}
    for c in COLLECTIONS:
        m = df["collection"].str.split(";").apply(lambda cs, c=c: c in cs).to_numpy()
        g = [groups[i] for i in np.flatnonzero(m)]
        by_collection[c] = {
            "images": int(m.sum()),
            "melanomas": int(y[m].sum()),
            **criteria(y[m], scores["P"][m, MEL], scores["KP1"][m, MEL], g),
        }
    result = {
        "run": run_info(),
        "plan": "docs/plans/valeur_ajoutee_peau_isic_inedit.md (commité avant tout téléchargement)",
        "kp1_sha256": frozen["kp1_sha256"],
        "metadata_sha256": file_fingerprint(METADATA),
        "images": {
            "selected": int(len(keep)),
            "near_duplicates": int(duplicate.sum()),
            "evaluated": len(df),
            "clusters": len(set(groups)),
            "with_patient_id": int(df["patient_id"].notna().sum()),
            "melanomas": int(y.sum()),
        },
        **primary,
        "verdict": verdict(primary),
        "macro_auroc": macro(y_all, scores, groups),
        "by_collection": by_collection,
        "duration_s": round(time.time() - start),
    }
    text = json.dumps(finite(result), indent=1, ensure_ascii=False, allow_nan=False)
    REPORT.write_text(text + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: result.get(k) for k in ("images", "false_alerts_per_100", "melanoma_auroc", "verdict")},
            indent=1,
            ensure_ascii=False,
        )
    )
    print(f"-> {REPORT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("etape", choices=["preparer", "representations", "rapport"])
    parser.add_argument("--panderm", type=Path, default=Path("third_party/panderm/panderm_large.pth"))
    parser.add_argument("--isic-root", type=Path, default=RAW / "isic2019")
    parser.add_argument("--kp1-dir", type=Path, default=Path("embeddings/kp1"))
    args = parser.parse_args()
    if args.etape == "preparer":
        prepare()
    elif args.etape == "representations":
        representations(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
