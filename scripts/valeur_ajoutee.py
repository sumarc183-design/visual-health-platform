#!/usr/bin/env python3
"""Visual Health (V) contre un modèle classique (K1, K2) et un modèle généraliste (K3), sur Jichi (CPU).

Plan `docs/plans/valeur_ajoutee.md`, commité le 17 décembre 2026 avant la lecture des stades de Jichi.
Quatre étapes, dans cet ordre ; chacune reprend là où elle s'est arrêtée :

    python scripts/valeur_ajoutee.py representations   # DINOv2-B des photos Jichi, aucun stade lu
    python scripts/valeur_ajoutee.py reglages          # réglage de K2, sur DeepDRiD et Messidor-2 seulement
    python scripts/valeur_ajoutee.py scores            # K2 réentraîné ; scores de « test » gardés en local
    python scripts/valeur_ajoutee.py rapport           # passage unique : seule étape qui mesure sur Jichi

K1 et les représentations DINOv2-B de RFMiD et d'EyePACS viennent de
`notebooks/kaggle_modele_classique.ipynb` (dossier `--kaggle`).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.adaptation_fdr26 import split_patients  # noqa: E402
from scripts.brset import bootstrap, patients_of  # noqa: E402
from scripts.confirmation_deepdrid import deepdrid_table  # noqa: E402
from scripts.confirmation_external import (  # noqa: E402
    CHECKPOINTS,
    SCREENING_HEAD,
    SCREENING_THRESHOLDS,
    embeddings,
    messidor_table,
)
from scripts.external_validation import quiet_scores  # noqa: E402
from scripts.green_analysis import external_labels  # noqa: E402
from scripts.jichi import IMAGES, image_table, read_grades  # noqa: E402
from scripts.modele_classique import ARCHITECTURE, IMAGE_SIZE, Classic, check_split, eyepacs_split, train  # noqa: E402
from scripts.quality_ddr_embeddings import EXPECTED_TENSOR_DIGEST, tensor_digest  # noqa: E402
from scripts.robustness_checks import load  # noqa: E402
from src.data.fundus_preprocess import PREPROCESS_VERSION, load_fundus_image  # noqa: E402
from src.eval.decision import choose_threshold  # noqa: E402
from src.eval.provenance import json_safe, run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.embedding_cache import EmbeddingCache, file_fingerprint, load_checked  # noqa: E402
from src.models.timm_backbones import DINOv2Backbone  # noqa: E402
from src.pipeline.served_head import load_served_head  # noqa: E402

PLAN = "docs/plans/valeur_ajoutee.md"
RESULT, SETTINGS = Path("results/valeur_ajoutee.json"), Path("results/valeur_ajoutee_reglages.json")
WORK = Path("embeddings/valeur_ajoutee")  # hors dépôt : scores par patient
DINOV2 = Path("third_party/dinov2/dinov2_vitb14_timm.pth")
JICHI_GREEN = Path("embeddings/jichi_crop-mask_392_green.npz")
JICHI_DINO = Path("embeddings/jichi_crop-mask_392_dinov2.npz")
SEED = 42
RATES, EPOCHS = (3e-5, 1e-4, 3e-4), (5, 15)  # grille de K2, fixée par le plan
SIMULATED_PATIENTS, SIMULATED_DRAWS = 100, 2
SIZES, DRAWS, REFERENCE_SIZE = (50, 100, 200), 10, 100
TARGET = 0.90
K3_RECIPE = (  # ajout daté du plan, 18 décembre 2026 : tête apprise sur le PC au moment du rapport
    "représentations DINOv2-B calculées sur Kaggle ; tête linéaire apprise sur le PC (fit_head : graine 42, "
    "30 époques, taux 1e-3, lots de 16) sur 1 920 images de RFMiD et les 80 % d'apprentissage d'EyePACS"
)
TRAINING_VARIANT = (  # variante du passage unique du 20 déc. 2026 (ajout daté du plan, 18 décembre)
    "lots de 16 tirés au hasard à chaque époque, dernier lot incomplet laissé de côté ; "
    "graine de K1 fixée après la construction du réseau"
)
CONTRACT = {"preprocess": "crop-mask", "preprocess_version": PREPROCESS_VERSION, "image_size": IMAGE_SIZE}


# --- Données --------------------------------------------------------------------------------------


def one_photo_per_eye(table: pd.DataFrame) -> pd.DataFrame:
    """Comme sur Jichi : la première photo de chaque œil, d'après l'ordre des noms."""
    return table.sort_values("key").drop_duplicates(["group", "eye"]).reset_index(drop=True)


def public_bases() -> dict[str, pd.DataFrame]:
    """Bases déjà lues par le projet, seules utilisées pour régler K2."""
    deepdrid = deepdrid_table(Path("data/raw/deepdrid/regular_fundus_images"))
    deepdrid["eye"] = deepdrid["key"].str.extract(r"_([lr])\d+$", expand=False)
    if deepdrid["eye"].isna().any():
        raise ValueError("nom d'image DeepDRiD inattendu")
    messidor = messidor_table(Path("data/raw/messidor2"))
    messidor["eye"] = messidor["key"]  # une photo par œil : chaque image est un œil
    return {"deepdrid": one_photo_per_eye(deepdrid), "messidor2": one_photo_per_eye(messidor)}


def load_images(paths: pd.Series) -> torch.Tensor:
    out = torch.empty((len(paths), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.uint8)
    for i, path in enumerate(paths):
        out[i] = (load_fundus_image(path, IMAGE_SIZE, "crop-mask") * 255).round().to(torch.uint8)
    return out


def dinov2_embeddings(table: pd.DataFrame, path: Path) -> np.ndarray:
    """Représentations DINOv2-B en 392 px ; enregistrées toutes les 400 images."""
    if tensor_digest(DINOV2) != EXPECTED_TENSOR_DIGEST:
        raise ValueError("poids DINOv2-B inattendus")
    cache = EmbeddingCache(path, meta={"checkpoint_sha256": file_fingerprint(DINOV2), **CONTRACT})
    todo = table[table["key"].isin(set(cache.missing(list(table["key"]))))]
    if len(todo):
        net = DINOv2Backbone(DINOV2, img_size=IMAGE_SIZE)
        for start in range(0, len(todo), 16):
            part = todo.iloc[start : start + 16]
            x = torch.stack([load_fundus_image(p, IMAGE_SIZE, "crop-mask") for p in part["path"]])
            sources = [file_fingerprint(p) for p in part["path"]]
            cache.add(list(part["key"]), net((x - net.input_mean) / net.input_std).numpy(), sources=sources)
            if start % 400 == 0:
                cache.save()
                print(f"  DINOv2-B {start + len(part)}/{len(todo)}", flush=True)
        cache.save()
    return cache.get(list(table["key"]))


# --- Modèles --------------------------------------------------------------------------------------


def load_k1(directory: Path) -> Classic:
    artifact = torch.load(directory / "k1_convnext_tiny.pt", map_location="cpu", weights_only=True)
    expected = {"architecture": ARCHITECTURE, **CONTRACT}
    if {k: artifact[k] for k in expected} != expected:
        raise ValueError("K1 appris avec une autre configuration")
    model = Classic()
    model.load_state_dict(artifact["state_dict"])
    return model.eval()


@torch.inference_mode()
def scores_of(model: Classic, images: torch.Tensor) -> np.ndarray:
    parts = [torch.sigmoid(model(images[i : i + 16].float() / 255))[:, 0] for i in range(0, len(images), 16)]
    return torch.cat(parts).double().numpy()


def draw_patients(groups: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    """Lignes de n patients tirés au hasard (tous si n est absent)."""
    patients = np.unique(groups)
    if n is not None:
        patients = np.random.default_rng(seed).choice(patients, n, replace=False)
    return np.flatnonzero(np.isin(groups, patients))


def k3_scores(kaggle: Path, rfmid_root: Path, X_eval: np.ndarray) -> np.ndarray:
    """Tête linéaire de K3, apprise sur les images et avec les réglages de la tête servie."""
    rfmid, eye = load("rfmid", rfmid_root, "train"), external_labels(Path("embeddings"), "eyepacs")
    y_eye = (eye["diagnosis"].to_numpy() >= 1).astype(np.float32)
    fit, held = eyepacs_split(y_eye, list(eye["group"]))
    check_split(held)
    with np.load(kaggle / "k1_eyepacs_validation.npz") as validation:
        if list(validation["keys"]) != list(eye["key"].iloc[held]):
            raise ValueError("K1 et la tête servie n'ont pas la même coupe d'EyePACS")
    name = "{}_crop-mask_392_dinov2_vitb14_timm.npz"
    X_rf, _ = load_checked(kaggle / name.format("rfmid"), rfmid.image_keys, CONTRACT)
    X_eye, _ = load_checked(kaggle / name.format("eyepacs"), list(eye["key"]), CONTRACT)
    X = np.vstack([X_rf, X_eye[fit]])
    y = np.concatenate([rfmid.df["DR"].to_numpy(np.float32), y_eye[fit]])
    return quiet_scores(X, y[:, None], X_eval).astype(np.float64)


# --- Étape 2 : réglage de K2, sans Jichi ----------------------------------------------------------


def patient_auroc(table: pd.DataFrame, p: np.ndarray) -> float:
    patients = patients_of(table, p)
    return float(roc_auc_score(patients["grade"] >= 1, patients["score_mean"]))


def best_setting(runs: list[dict]) -> dict:
    """Réglage de meilleure AUROC moyenne ; chaque base compte autant."""
    frame = pd.DataFrame(runs)
    by_base = frame.groupby(["lr", "epochs", "base"])["auroc"].mean()
    means = by_base.groupby(["lr", "epochs"]).mean()
    lr, epochs = means.idxmax()
    table = [{"lr": float(a), "epochs": int(b), "mean_auroc": float(v)} for (a, b), v in means.items()]
    return {"lr": float(lr), "epochs": int(epochs), "settings": table}


def choose_setting(kaggle: Path) -> None:
    if SETTINGS.exists():
        raise SystemExit(f"{SETTINGS} existe déjà : le réglage de K2 est figé")
    WORK.mkdir(parents=True, exist_ok=True)
    progress = WORK / "reglages_en_cours.json"
    identity = file_fingerprint(kaggle / "k1_convnext_tiny.pt")
    state = json.loads(progress.read_text(encoding="utf-8")) if progress.exists() else {"k1": identity, "runs": []}
    if state["k1"] != identity:
        raise ValueError("essais commencés avec un autre K1")
    done = {(r["base"], r["draw"], r["lr"], r["epochs"]) for r in state["runs"]}
    before = {}
    for base, table in public_bases().items():
        images, groups = load_images(table["path"]), table["group"].to_numpy()
        y = (table["grade"].to_numpy() >= 1).astype(int)
        before[base] = patient_auroc(table, scores_of(load_k1(kaggle), images))
        for draw, lr, epochs in itertools.product(range(SIMULATED_DRAWS), RATES, EPOCHS):
            if (base, draw, lr, epochs) in done:
                continue
            chosen = draw_patients(groups, SIMULATED_PATIENTS, draw)
            others = np.setdiff1d(np.arange(len(table)), chosen)
            model = train(load_k1(kaggle), images[chosen], y[chosen], lr=lr, epochs=epochs, seed=draw, device="cpu")
            auroc = patient_auroc(table.iloc[others], scores_of(model, images[others]))
            state["runs"].append({"base": base, "draw": draw, "lr": lr, "epochs": epochs, "auroc": auroc})
            progress.write_text(json.dumps(state, indent=1), encoding="utf-8")
            print(f"{base} tirage {draw}, taux {lr:g}, {epochs} époques : AUROC {auroc:.4f}", flush=True)
    report = {
        "plan": PLAN,
        "run": run_info(),
        "k1_fingerprint": identity,
        "k1_auroc_before_all_patients": before,
        **best_setting(state["runs"]),
        "runs": state["runs"],
    }
    SETTINGS.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print("réglage retenu :", report["lr"], report["epochs"])


# --- Étape 3 : scores sur la moitié « test », sans mesure -------------------------------------------


def jichi_split(root: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    table = read_grades(root, image_table(root))
    tune, test = split_patients(table["group"].to_numpy(), table["grade"].to_numpy(), SEED)
    return table, tune, test


def k2_runs() -> list[tuple[str, int | None, int]]:
    return [(f"k2_{n}_{seed}", n, seed) for n in SIZES for seed in range(DRAWS)] + [("k2_all_0", None, 0)]


def run_meta(setting: dict, name: str, n: int | None, seed: int) -> dict[str, float | int | str]:
    """Ce qui identifie un modèle de l'étape « scores » : K1, et pour K2 son réglage, sa graine, son effectif."""
    if name == "k1":
        return {"k1": setting["k1_fingerprint"], "lr": 0.0, "epochs": 0, "seed": 0, "size": 0}
    lr, epochs = float(setting["lr"]), int(setting["epochs"])
    return {"k1": setting["k1_fingerprint"], "lr": lr, "epochs": epochs, "seed": seed, "size": -1 if n is None else n}


def save_scores(path: Path, keys: np.ndarray, p: np.ndarray, seconds: float, meta: dict) -> None:
    """Écrit sous un nom provisoire puis renomme : un fichier présent est toujours complet."""
    draft = path.with_name(path.name + ".tmp")
    with open(draft, "wb") as handle:
        np.savez(handle, keys=keys, p=p, training_seconds=seconds, **meta)
    os.replace(draft, path)


def check_scores(path: Path, keys: np.ndarray, meta: dict) -> tuple[np.ndarray, float]:
    """Relit un fichier de scores et refuse tout ce qui ne correspond pas au calcul attendu."""
    try:
        with np.load(path) as data:
            saved = {k: data[k] for k in data.files}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"{path} illisible ({error}) : le supprimer pour le recalculer") from error
    missing = {"keys", "p", "training_seconds", *meta} - set(saved)
    if missing:
        raise ValueError(f"{path} : champs absents {sorted(missing)}")
    if list(saved["keys"]) != list(keys):
        raise ValueError(f"{path} : scores d'une autre coupe de Jichi")
    for field, value in meta.items():
        if saved[field].item() != value:
            raise ValueError(f"{path} : {field} vaut {saved[field].item()}, {value} attendu")
    p = np.asarray(saved["p"], dtype=np.float64)
    if p.shape != (len(keys),) or not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
        raise ValueError(f"{path} : scores de forme ou de valeurs inattendues")
    seconds = float(saved["training_seconds"])
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError(f"{path} : durée d'apprentissage invalide")
    return p, seconds


def score_runs() -> list[tuple[str, int | None, int]]:
    return [("k1", 0, 0), *k2_runs()]


def compute_scores(root: Path, kaggle: Path) -> None:
    """Réentraîne K2 ; n'affiche et ne calcule aucune performance."""
    setting = json.loads(SETTINGS.read_text(encoding="utf-8"))
    if setting["k1_fingerprint"] != file_fingerprint(kaggle / "k1_convnext_tiny.pt"):
        raise ValueError("réglage choisi avec un autre K1")
    if setting["lr"] not in RATES or setting["epochs"] not in EPOCHS:
        raise ValueError("réglage hors de la grille du plan")
    WORK.mkdir(parents=True, exist_ok=True)
    table, tune, test = jichi_split(root)
    keys = table["key"].to_numpy(str)[test]
    todo = []
    for name, n, seed in score_runs():
        path = WORK / f"{name}.npz"
        if path.exists():
            check_scores(path, keys, run_meta(setting, name, n, seed))  # un fichier faux arrête tout
        else:
            todo.append((name, n, seed))
    if not todo:
        return
    images = load_images(table["path"])
    test_images, tune_images = images[torch.from_numpy(test)], images[torch.from_numpy(tune)]
    y, groups = (table["grade"].to_numpy()[tune] >= 1).astype(int), table["group"].to_numpy()[tune]
    for name, n, seed in todo:
        start, model = time.time(), load_k1(kaggle)
        if name != "k1":
            rows = draw_patients(groups, n, seed)
            settings = {"lr": setting["lr"], "epochs": setting["epochs"], "seed": seed, "device": "cpu"}
            model = train(model, tune_images[rows], y[rows], **settings)
        seconds = time.time() - start
        p = scores_of(model, test_images)
        save_scores(WORK / f"{name}.npz", keys, p, seconds, run_meta(setting, name, n, seed))
        print(f"{name} : apprentissage {seconds / 60:.1f} min, scores enregistrés", flush=True)


# --- Étape 4 : mesures, passage unique ----------------------------------------------------------------


def compare(sick: np.ndarray, scores: dict[str, np.ndarray]) -> dict:
    """AUROC par patient, et écart V − chaque autre ; un modèle à plusieurs tirages compte par leur moyenne.

    `scores` : une matrice (tirages, patients) par modèle.
    """

    def measure(i: np.ndarray) -> dict[str, float]:
        out = {m: float(np.mean([roc_auc_score(sick[i], p[i]) for p in rows])) for m, rows in scores.items()}
        return out | {f"V_minus_{m}": out["V"] - out[m] for m in scores if m != "V"}

    point, ci = measure(np.arange(len(sick))), bootstrap(len(sick), measure)
    return {name: {"value": point[name], "ci95": ci[name]} for name in point}


def alerts_at_equal_sensitivity(sick: np.ndarray, rows: np.ndarray) -> dict:
    """Pour 100 examens, seuil lu sur « test » : comparaison, pas performance en service."""
    out = []
    for p in rows:
        decided = p >= choose_threshold(sick.astype(int), p, "sensitivity", TARGET)
        out.append((np.mean(decided & ~sick), np.mean(~decided & sick), np.mean(~decided[~sick])))
    false_alerts, missed, specificity = np.mean(out, axis=0)
    return {
        "false_alerts_per_100": round(100 * float(false_alerts), 1),
        "missed_per_100": round(100 * float(missed), 1),
        "specificity": float(specificity),
    }


def verdict(comparison: dict) -> dict:
    beaten = {m: comparison[f"V_minus_{m}"]["ci95"][0] > 0 for m in ("K1", f"K2_{REFERENCE_SIZE}", "K3")}
    return {"V_beats": beaten, "superiority": all(beaten.values())}


def report_results(root: Path, kaggle: Path, rfmid_root: Path) -> None:
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")
    setting = json.loads(SETTINGS.read_text(encoding="utf-8"))
    names = [name for name, _, _ in score_runs()]
    missing = [name for name in names if not (WORK / f"{name}.npz").exists()]
    if missing:
        raise SystemExit(f"étape « scores » incomplète : {len(missing)} modèle(s) manquant(s)")
    # Tout ce qui peut échouer sans lire de performance est contrôlé avant de réserver le passage.
    table, _, test = jichi_split(root)
    part = table[test].reset_index(drop=True)
    saved, seconds = {}, {}
    for name, n, seed in score_runs():
        meta = run_meta(setting, name, n, seed)
        saved[name], seconds[name] = check_scores(WORK / f"{name}.npz", part["key"].to_numpy(str), meta)
    k3_inputs = [
        "k1_eyepacs_validation.npz",
        *(f"{b}_crop-mask_392_dinov2_vitb14_timm.npz" for b in ("rfmid", "eyepacs")),
    ]
    absent = [str(kaggle / f) for f in k3_inputs if not (kaggle / f).exists()]
    absent += [str(f) for f in (JICHI_GREEN, JICHI_DINO, DINOV2) if not f.exists()]
    if absent:
        raise SystemExit(f"entrées absentes, passage non réservé : {absent}")
    # Modèles, représentations, tête servie et K3 : tout est préparé hors mesure, avant la réservation.
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    X_green = embeddings(table, "green", JICHI_GREEN)
    X_dino = dinov2_embeddings(table, JICHI_DINO)
    models = {
        "V": [served.probabilities(X_green[test])[:, 0]],
        "K1": [saved["k1"]],
        **{f"K2_{n}": [saved[f"k2_{n}_{seed}"] for seed in range(DRAWS)] for n in SIZES},
        "K2_all": [saved["k2_all_0"]],
        "K3": [k3_scores(kaggle, rfmid_root, X_dino[test])],
    }
    for name, rows in models.items():
        for p in rows:
            if p.shape != (len(part),) or not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
                raise ValueError(f"{name} : scores de forme ou de valeurs inattendues, passage non réservé")

    def patients(p: np.ndarray) -> np.ndarray:
        return patients_of(part, p)["score_mean"].to_numpy()

    scores = {m: np.stack([patients(p) for p in rows]) for m, rows in models.items()}
    inputs = {
        "settings": file_fingerprint(SETTINGS),
        "jichi_labels": file_fingerprint(root / IMAGES / "list.csv"),
        "jichi_green": file_fingerprint(JICHI_GREEN),
        "jichi_dinov2": file_fingerprint(JICHI_DINO),
        **{f"kaggle/{name}": file_fingerprint(kaggle / name) for name in k3_inputs},
    }
    with single_run(RESULT) as save:  # réservé juste avant la première mesure
        sick = patients_of(part, models["V"][0])["grade"].to_numpy() >= 1
        comparison = compare(sick, scores)
        draws = {f"K2_{n}": [float(roc_auc_score(sick, p)) for p in scores[f"K2_{n}"]] for n in SIZES}
        save(
            json_safe(
                {
                    "plan": PLAN,
                    "run": run_info(),
                    "k1_fingerprint": setting["k1_fingerprint"],
                    "k2_setting": {"lr": setting["lr"], "epochs": setting["epochs"]},
                    "training_variant": TRAINING_VARIANT,
                    "k3_recipe": K3_RECIPE,
                    "inputs_sha256_16": inputs,
                    "served_head": served.identity,
                    "test_patients": {"all": len(sick), "with_retinopathy": int(sick.sum())},
                    "auroc": comparison,
                    "auroc_range_over_draws": {m: [min(v), max(v)] for m, v in draws.items()},
                    "verdict": verdict(comparison),
                    "at_sensitivity_0_90": {m: alerts_at_equal_sensitivity(sick, p) for m, p in scores.items()},
                    "k2_training_minutes": {
                        str(n or "all"): float(
                            np.mean([seconds[name] for name, size, _ in k2_runs() if size == n]) / 60
                        )
                        for n in (*SIZES, None)
                    },
                }
            )
        )
    print("AUROC :", {m: round(comparison[m]["value"], 3) for m in scores})
    print("verdict :", verdict(comparison))


def main() -> None:
    steps: dict[str, Callable[[argparse.Namespace], None]] = {
        "representations": lambda a: print(
            len(dinov2_embeddings(image_table(a.root), JICHI_DINO)),
            "représentations prêtes, aucun stade lu",
        ),
        "reglages": lambda a: choose_setting(a.kaggle),
        "scores": lambda a: compute_scores(a.root, a.kaggle),
        "rapport": lambda a: report_results(a.root, a.kaggle, a.rfmid_root),
    }
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=steps)
    parser.add_argument("--root", type=Path, default=Path("data/raw/jichi"))
    parser.add_argument("--rfmid-root", type=Path, default=Path("data/raw/rfmid"))
    parser.add_argument("--kaggle", type=Path, default=Path("embeddings/k1_k3"))
    args = parser.parse_args()
    if args.step != "rapport":
        # Le passage unique du 20 déc. a utilisé l'ancienne variante d'apprentissage, corrigée depuis :
        # refaire des réglages ou des scores avec ce script mélangerait deux variantes.
        raise SystemExit("comparaison close le 20 déc. 2026 : une nouvelle comparaison demande un nouveau plan")
    steps[args.step](args)


if __name__ == "__main__":
    main()
