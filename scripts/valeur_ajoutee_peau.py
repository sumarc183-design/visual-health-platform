#!/usr/bin/env python3
"""Évaluation du plan `docs/plans/valeur_ajoutee_peau.md` : P, KP1 et KP3 sur DERM12345 (CPU).

Deux étapes, dans cet ordre :

1. `figer` : contrôle l'archive Kaggle de KP1 (configuration, scores de validation redonnés sur ce
   PC) et écrit son empreinte dans `results/valeur_ajoutee_peau_kp1.json`, à commiter. Aucune image
   de DERM12345 ni du test ISIC 2019 n'est lue.
2. `rapport` : passage unique, refusé si le rapport existe déjà ou si les poids de KP1 ne sont pas
   ceux figés. Écrit `results/valeur_ajoutee_peau.json` (totaux seulement).

Modèles, inchangés : P (tête servie, `heads/isic2019_panderm_head.pt`, représentations PanDerm en
cache), KP1 (ConvNeXt-Tiny de `scripts/modele_classique_peau.py`), KP3 (ancienne tête DINOv2-B,
`heads/isic2019_dinov2b_head.pt` ; représentations DINOv2-B de DERM12345 calculées ici, en cache).

DERM12345 comme le 19 novembre : dermoscopies seulement, correspondance `DERM_TO_ISIC`, images
quasi identiques à une image d'apprentissage d'ISIC 2019 exclues (cosinus PanDerm >= 0,999). IC à
95 % par bootstrap apparié sur les patients (1 000 tirages). Critère : AUROC du mélanome, écarts
P − KP1 et P − KP3. Utilité : fausses alertes pour 100 lésions non mélaniques à sensibilité 0,90
(seuil lu sur DERM12345, pour chaque modèle) ; AUROC macro ; test ISIC 2019 pour situer.

    python scripts/valeur_ajoutee_peau.py figer --kp1-dir <archive décompressée> --isic-root data/raw/isic2019
    python scripts/valeur_ajoutee_peau.py rapport --kp1-dir <archive décompressée> --isic-root data/raw/isic2019 \\
        --derm-root data/raw/derm12345 --dinov2 third_party/dinov2/dinov2_vitb14_timm.pth
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dermatology_analysis import ImageList  # noqa: E402
from scripts.isic2020_external import near_duplicates  # noqa: E402
from scripts.modele_classique_peau import ARCHITECTURE, IMAGE_SIZE, ClassicSkin, macro_auroc  # noqa: E402
from scripts.panderm_derm12345 import MEL, derm_targets  # noqa: E402
from scripts.train_modality_router_v2 import Item, embed  # noqa: E402
from src.data.isic_dataset import CLASS_NAMES, SKIN_TRANSFORM, ISIC2019Dataset, load_skin_image  # noqa: E402
from src.eval.decision import choose_threshold  # noqa: E402
from src.eval.metrics import auroc_ci, bootstrap_auroc_ci, paired_bootstrap_diff  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.classifier_head import sigmoid_scores  # noqa: E402
from src.models.embedding_cache import KNOWN_CHECKPOINTS, EmbeddingCache, file_fingerprint, load_embeddings  # noqa: E402
from src.models.timm_backbones import DINOV2_IMAGE_SIZE, PANDERM_IMAGE_SIZE, DINOv2Backbone  # noqa: E402
from src.pipeline.served_head import load_served_head  # noqa: E402

FROZEN = Path("results/valeur_ajoutee_peau_kp1.json")
REPORT = Path("results/valeur_ajoutee_peau.json")
P_HEAD, KP3_HEAD = Path("heads/isic2019_panderm_head.pt"), Path("heads/isic2019_dinov2b_head.pt")
EMBEDDINGS_19 = Path("embeddings_derm")
DERM_PANDERM = Path("embeddings/derm12345_panderm_large.npz")
DERM_DINOV2 = Path("embeddings/derm12345_dinov2_vitb14.npz")
TARGET = 0.90
VALIDATION_GAP = 1e-2  # GPU en demi-précision sur Kaggle, CPU en simple précision ici (ajout daté du 24 déc.)
AUROC_GAP = 1e-4  # AUROC macro de validation : PC contre Kaggle, époque retenue
P_STUDY = Path("results/panderm_derm12345.json")  # AUROC du mélanome de P publiée le 19 nov.


# --- KP1 -------------------------------------------------------------------------------------------


def load_kp1(directory: Path) -> ClassicSkin:
    artifact = torch.load(directory / "kp1_convnext_tiny.pt", map_location="cpu", weights_only=True)
    expected = {"architecture": ARCHITECTURE, "image_size": IMAGE_SIZE, "transform": SKIN_TRANSFORM}
    if {k: artifact.get(k) for k in expected} != expected or list(artifact.get("class_names", [])) != CLASS_NAMES:
        raise ValueError("KP1 appris avec une autre configuration")
    model = ClassicSkin()
    model.load_state_dict(artifact["state_dict"])
    return model.eval()


@torch.inference_mode()
def kp1_scores(model: ClassicSkin, paths: list[Path], batch: int = 32) -> np.ndarray:
    """Probabilités (N, 8) ; images chargées par lots avec la transformation de la tête servie."""
    out = []
    for i in range(0, len(paths), batch):
        x = torch.stack([load_skin_image(p, IMAGE_SIZE) for p in paths[i : i + batch]])
        out.append(torch.sigmoid(model(x)).double().numpy())
        if (i // batch) % 50 == 0:
            print(f"  KP1 {i + len(x)}/{len(paths)}", flush=True)
    return np.concatenate(out)


def freeze(kp1_dir: Path, isic_root: Path) -> None:
    """Étape 1 : contrôle de l'archive et empreinte de KP1. Ne lit ni DERM12345 ni le test ISIC 2019."""
    if FROZEN.exists():
        raise SystemExit(f"{FROZEN} existe déjà : KP1 est figé")
    report = json.loads((kp1_dir / "kp1.json").read_text(encoding="utf-8"))
    model = load_kp1(kp1_dir)
    val = ISIC2019Dataset(isic_root, "val", image_size=IMAGE_SIZE)
    with np.load(kp1_dir / "kp1_isic2019_validation.npz") as archived:
        if list(archived["keys"]) != val.image_keys:
            raise ValueError("clés de validation différentes de celles de la tête servie")
        kaggle = archived["p"].astype(np.float64)
    here = kp1_scores(model, [val.image_path(i) for i in range(len(val))])
    gap = float(np.abs(here - kaggle).max())
    if gap > VALIDATION_GAP:
        raise ValueError(f"KP1 ne redonne pas ses scores de validation sur ce PC (écart {gap:.2e})")
    y_val = val.df[CLASS_NAMES].to_numpy(np.float32)
    kaggle_auroc = next(h["validation_macro_auroc"] for h in report["history"] if h["epoch"] == report["best_epoch"])
    if abs(macro_auroc(y_val, here) - kaggle_auroc) > AUROC_GAP:
        raise ValueError("KP1 ne redonne pas son AUROC de validation sur ce PC")
    frozen = {
        "plan": "docs/plans/valeur_ajoutee_peau.md",
        "kp1_sha256": file_fingerprint(kp1_dir / "kp1_convnext_tiny.pt"),
        "best_epoch": report["best_epoch"],
        "training_images": report["training_images"],
        "config": report["config"],
        "validation_macro_auroc": macro_auroc(y_val, here),
        "validation_max_gap_kaggle_vs_pc": gap,
        "kaggle_run": report["run"],
        "frozen_by": run_info(),
    }
    FROZEN.write_text(json.dumps(frozen, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"KP1 figé : {frozen['kp1_sha256']}, époque {frozen['best_epoch']},",
        f"AUROC macro de validation {frozen['validation_macro_auroc']:.4f}",
    )
    print(f"-> {FROZEN} (à commiter avant l'étape rapport)")


# --- Mesures ---------------------------------------------------------------------------------------


def false_alerts(y: np.ndarray, p: np.ndarray) -> dict:
    """Mélanome à sensibilité 0,90, seuil lu sur la base évaluée : comparaison, pas performance en service."""
    decided = p >= choose_threshold(y.astype(int), p, "sensitivity", TARGET)
    negatives = y == 0
    return {
        "sensitivity": float(decided[y == 1].mean()),
        "false_alerts_per_100_non_melanoma": round(100 * float(decided[negatives].mean()), 1),
    }


def compare(y: np.ndarray, scores: dict[str, np.ndarray], groups: list[str]) -> dict:
    """AUROC (mélanome et macro des classes présentes) et écarts appariés P − chaque autre modèle."""
    present = [c for i, c in enumerate(CLASS_NAMES) if 0 < y[:, i].sum() < len(y)]
    cols = [CLASS_NAMES.index(c) for c in present]
    out: dict = {"positives": {c: int(y[:, CLASS_NAMES.index(c)].sum()) for c in present}}
    for name, s in scores.items():
        ci = bootstrap_auroc_ci(y[:, cols], s[:, cols], present, groups)["auroc_macro_ci"]
        out[name] = {
            "melanoma": auroc_ci(y[:, MEL], s[:, MEL], groups),
            "macro": {"auroc": macro_auroc(y[:, cols], s[:, cols]), "ci": ci},
            "at_sensitivity_0_90": false_alerts(y[:, MEL], s[:, MEL]),
        }
    for other in (m for m in scores if m != "P"):
        diff = paired_bootstrap_diff(y[:, cols], scores[other][:, cols], scores["P"][:, cols], present, groups)
        out[f"P_minus_{other}"] = {"melanoma": diff["MEL"], "macro": diff["macro"]}
    return out


def verdict(derm: dict) -> dict:
    """Lecture du tableau fixé par le plan, sur l'AUROC du mélanome."""
    low = {m: derm[f"P_minus_{m}"]["melanoma"]["ci"][0] for m in ("KP1", "KP3")}
    high = {m: derm[f"P_minus_{m}"]["melanoma"]["ci"][1] for m in ("KP1", "KP3")}
    beats = {m: low[m] > 0 for m in low}
    if beats["KP1"] and beats["KP3"]:
        line = "P bat KP1 et KP3"
    elif beats["KP1"]:
        line = "P bat KP1, pas KP3"
    elif high["KP1"] < 0:
        line = "KP1 bat P"
    else:
        line = "P ne bat pas KP1"
    return {"P_beats": beats, "beaten_by": {m: high[m] < 0 for m in high}, "plan_line": line}


def derm12345(root: Path) -> tuple[pd.DataFrame, dict[str, Path]]:
    md = pd.read_csv(root / "metadata.csv")
    md = md[md["image_type"] == "dermoscopic"].reset_index(drop=True)
    paths = {p.stem: p for p in (root / "images").glob("*.jpg")}
    missing = set(md["isic_id"]) - set(paths)
    if missing:
        raise FileNotFoundError(f"{len(missing)} images DERM12345 absentes, ex. {sorted(missing)[:3]}")
    return md, paths


def report(args: argparse.Namespace) -> None:
    """Étape 2 : passage unique."""
    if REPORT.exists():
        raise SystemExit(f"{REPORT} existe déjà : passage unique")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    if file_fingerprint(args.kp1_dir / "kp1_convnext_tiny.pt") != frozen["kp1_sha256"]:
        raise ValueError("poids de KP1 différents de ceux figés")
    dinov2_fp = file_fingerprint(args.dinov2)
    head_p = load_served_head(P_HEAD, KNOWN_CHECKPOINTS["panderm"]).head
    head_kp3 = load_served_head(KP3_HEAD, dinov2_fp).head
    kp1 = load_kp1(args.kp1_dir)
    start = time.time()

    train19 = ImageList(args.isic_root, "train")
    P19_train = load_embeddings(EMBEDDINGS_19, "isic2019", train19.keys, "panderm", preprocess="none")

    md, paths = derm12345(args.derm_root)
    keys = [f"derm12345/{i}" for i in md["isic_id"]]
    p_meta = {"checkpoint_sha256": KNOWN_CHECKPOINTS["panderm"], "image_size": PANDERM_IMAGE_SIZE}
    cache_p = EmbeddingCache(DERM_PANDERM, meta={**p_meta, "transform": SKIN_TRANSFORM})
    if cache_p.missing(keys):
        raise FileNotFoundError("représentations PanDerm de DERM12345 incomplètes")
    Pd = cache_p.get(keys)
    items = [
        Item(k, g, lambda p=paths[i]: Image.open(p), lambda p=paths[i]: file_fingerprint(p))
        for k, i, g in zip(keys, md["isic_id"], md["patient_id"], strict=True)
    ]
    print("Représentations DINOv2-B de DERM12345...", flush=True)
    a_meta = {"checkpoint_sha256": dinov2_fp, "image_size": DINOV2_IMAGE_SIZE, "transform": SKIN_TRANSFORM}
    Ad = embed(items, DINOv2Backbone(args.dinov2), EmbeddingCache(DERM_DINOV2, meta=a_meta))

    duplicate = near_duplicates(Pd, P19_train)
    keep = ~duplicate
    y, groups = derm_targets(md["diagnosis_3"])[keep], list(md["patient_id"].to_numpy()[keep])
    print("Scores de KP1 sur DERM12345...", flush=True)
    scores = {
        "P": sigmoid_scores(head_p, Pd[keep]),
        "KP1": kp1_scores(kp1, [paths[i] for i in md["isic_id"][keep]]),
        "KP3": sigmoid_scores(head_kp3, Ad[keep]),
    }
    derm = {
        "images": {
            "total": len(md),
            "near_duplicates": int(duplicate.sum()),
            "evaluated": int(keep.sum()),
            "patients": len(set(groups)),
            "melanomas": int(y[:, MEL].sum()),
        },
        **compare(y, scores, groups),
    }
    published = json.loads(P_STUDY.read_text(encoding="utf-8"))["derm12345"]["head_p"]["melanoma"]["auroc"]
    p_check = abs(derm["P"]["melanoma"]["auroc"] - published)
    if p_check > 1e-4:
        raise ValueError(f"P ne redonne pas son AUROC du 19 novembre (écart {p_check:.4f})")

    print("Test ISIC 2019...", flush=True)
    test = ImageList(args.isic_root, "test")
    test_ds = ISIC2019Dataset(args.isic_root, "test", image_size=IMAGE_SIZE)
    if test_ds.image_keys != test.keys:
        raise ValueError("clés du test ISIC 2019 incohérentes")
    test_scores = {
        "P": sigmoid_scores(
            head_p, load_embeddings(EMBEDDINGS_19, "isic2019", test.keys, "panderm", preprocess="none")
        ),
        "KP1": kp1_scores(kp1, [test_ds.image_path(i) for i in range(len(test_ds))]),
        "KP3": sigmoid_scores(
            head_kp3, load_embeddings(EMBEDDINGS_19, "isic2019", test.keys, "dinov2", preprocess="none")
        ),
    }
    isic_test = compare(test.targets, test_scores, list(test.lesions))

    result = {
        "run": run_info(),
        "plan": "docs/plans/valeur_ajoutee_peau.md (commité avant l'apprentissage de KP1)",
        "kp1": frozen,
        "heads": {"P": str(P_HEAD), "KP3": str(KP3_HEAD), "dinov2_sha256": dinov2_fp},
        "derm12345": derm,
        "verdict": verdict(derm),
        "isic2019_test": isic_test,
        "duration_s": round(time.time() - start),
    }
    REPORT.write_text(json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    for m in scores:
        d = derm[m]
        print(f"{m:4s} mélanome {d['melanoma']} | fausses alertes {d['at_sensitivity_0_90']}")
    for m in ("KP1", "KP3"):
        print(f"P − {m} :", derm[f"P_minus_{m}"]["melanoma"])
    print("Verdict :", result["verdict"]["plan_line"])
    print(f"-> {REPORT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("etape", choices=["figer", "rapport"])
    parser.add_argument("--kp1-dir", type=Path, required=True)
    parser.add_argument("--isic-root", type=Path, required=True)
    parser.add_argument("--derm-root", type=Path)
    parser.add_argument("--dinov2", type=Path)
    args = parser.parse_args()
    if args.etape == "figer":
        freeze(args.kp1_dir, args.isic_root)
    else:
        if args.derm_root is None or args.dinov2 is None:
            parser.error("rapport : --derm-root et --dinov2 sont nécessaires")
        report(args)


if __name__ == "__main__":
    main()
