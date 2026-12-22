#!/usr/bin/env python3
"""Plan `docs/plans/tete_riche.md`, étape 1 : une tête non linéaire (B1) sur RETFound-Green figé.

B1 apprend sur exactement les images de la tête servie (V) : RFMiD « train » et la partie
« apprentissage » d'EyePACS, coupée par patient comme pour V. Réglages, époque et seuil choisis sur la
seule validation EyePACS (998 images). Puis, une seule fois, mesure exploratoire sur les bases déjà
lues (Messidor-2, DeepDRiD, IDRiD, FDR26, moitié « test » de Jichi) : AUROC par image et fausses
alertes pour 100 images à sensibilité 0,90. Règle fixée par le plan : gain moyen d'AUROC ≥ +0,02.

Avant toute mesure de B1, le script vérifie qu'il redonne exactement les scores publiés de V
(archives de confirmation et rapport du 20 décembre sur Jichi).

    python scripts/tete_riche.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.brset import patients_of  # noqa: E402
from scripts.confirmation_external import (  # noqa: E402
    CHECKPOINTS,
    SCREENING_HEAD,
    SCREENING_THRESHOLDS,
    embeddings,
    load_served_head,
)
from scripts.dr_screening_sensitivity import MODEL, TARGET  # noqa: E402
from scripts.green_analysis import cached, external_labels  # noqa: E402
from scripts.robustness_checks import load  # noqa: E402
from scripts.valeur_ajoutee import JICHI_GREEN, jichi_split  # noqa: E402
from src.eval.decision import choose_threshold  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.classifier_head import head_sha256  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/tete_riche.md"
RESULT = Path("results/tete_riche.json")
HEAD_OUT = Path("heads/dr_screening_b1_head.pt")
EMBEDDINGS = Path("embeddings")
BASES = ("messidor2", "deepdrid", "idrid", "fdr26")
GRID = [(h, d, lr) for h in (256, 1024) for d in (0.2, 0.5) for lr in (1e-3, 3e-4)]
SELECTION_SEEDS, FINAL_SEED = (0, 1, 2), 42
EPOCHS, BATCH, WEIGHT_DECAY = 100, 64, 1e-2
GAIN = 0.02  # gain moyen d'AUROC qui fait passer à l'étape 2 (BRSET)
VALIDATION_IMAGES = 998
TOLERANCE = 1e-5


class MLPHead(nn.Module):
    """Une couche cachée : Linear → GELU → Dropout → Linear (une sortie, rétinopathie)."""

    def __init__(self, dim: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def scores(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)))).numpy()[:, 0]


def train_mlp(
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden: int,
    dropout: float,
    lr: float,
    seed: int,
    epochs: int = EPOCHS,
) -> tuple[MLPHead, float, int]:
    """Apprend B1 ; garde l'époque de meilleure AUROC de validation. Renvoie (tête, AUROC, époque)."""
    torch.manual_seed(seed)
    model = MLPHead(X.shape[1], hidden, dropout)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()
    data = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    labels = torch.from_numpy(np.asarray(y, dtype=np.float32))[:, None]
    best = (-1.0, 0, None)
    for epoch in range(1, epochs + 1):
        model.train()
        for index in torch.randperm(len(data), generator=generator).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            criterion(model(data[index]), labels[index]).backward()
            optimizer.step()
        auroc = float(roc_auc_score(y_val, scores(model, X_val)))
        if auroc > best[0]:
            best = (auroc, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    return model.eval(), best[0], best[1]


def select(X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, epochs: int = EPOCHS) -> dict:
    """AUROC de validation moyenne sur 3 graines pour chaque réglage ; le meilleur est gardé."""
    grid = []
    for hidden, dropout, lr in GRID:
        runs = [
            train_mlp(X, y, X_val, y_val, hidden=hidden, dropout=dropout, lr=lr, seed=s, epochs=epochs)
            for s in SELECTION_SEEDS
        ]
        grid.append(
            {
                "hidden": hidden,
                "dropout": dropout,
                "lr": lr,
                "validation_auroc": float(np.mean([a for _, a, _ in runs])),
            }
        )
    best = max(grid, key=lambda row: row["validation_auroc"])
    return {"grid": grid, "chosen": {k: best[k] for k in ("hidden", "dropout", "lr")}}


def at_sensitivity(y: np.ndarray, p: np.ndarray) -> dict:
    """Seuil lu sur la base elle-même, même méthode pour V et B1 : comparaison, pas service."""
    sick = y.astype(bool)
    decided = p >= choose_threshold(y.astype(int), p, "sensitivity", TARGET)
    return {
        "false_alerts_per_100": round(100 * float(np.mean(decided & ~sick)), 1),
        "specificity": float(np.mean(~decided[~sick])),
        "sensitivity": float(np.mean(decided[sick])),
    }


def compare(y: np.ndarray, p_v: np.ndarray, p_b1: np.ndarray) -> dict:
    auroc_v, auroc_b1 = float(roc_auc_score(y, p_v)), float(roc_auc_score(y, p_b1))
    return {
        "images": int(len(y)),
        "with_dr": int(y.sum()),
        "auroc": {"V": auroc_v, "B1": auroc_b1, "B1_minus_V": auroc_b1 - auroc_v},
        "at_sensitivity_0_90": {"V": at_sensitivity(y, p_v), "B1": at_sensitivity(y, p_b1)},
    }


def rule_met(bases: dict) -> bool:
    return float(np.mean([b["auroc"]["B1_minus_V"] for b in bases.values()])) >= GAIN


def training_data(rfmid_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mêmes images et même coupe que `scripts/save_dr_screening_head.py`."""
    train = load("rfmid", rfmid_root, "train")
    X_rf = cached(EMBEDDINGS, MODEL, "rfmid", train.image_keys)
    eye = external_labels(EMBEDDINGS, "eyepacs")
    X_eye = cached(EMBEDDINGS, MODEL, "eyepacs", list(eye["key"]))
    y_eye = (eye["diagnosis"].to_numpy() >= 1).astype(np.float32)
    fit, held = next(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X_eye, y_eye, groups=eye["group"]))
    if len(held) != VALIDATION_IMAGES:
        raise ValueError(f"validation EyePACS de {len(held)} images, {VALIDATION_IMAGES} attendues")
    X = np.vstack([X_rf, X_eye[fit]]).astype(np.float32)
    y = np.concatenate([train.df["DR"].to_numpy(np.float32), y_eye[fit]])
    return X, y, X_eye[held].astype(np.float32), y_eye[held]


def development_bases(served, jichi_root: Path) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(représentations, étiquettes, scores de V) par base ; V doit redonner les scores publiés."""
    out = {}
    for name in BASES:
        with np.load(f"results/confirmation_{name}.npz", allow_pickle=False) as f:
            z = {k: f[k] for k in f.files}
        with np.load(EMBEDDINGS / f"{name}_crop-mask_392_green.npz", allow_pickle=False) as f:
            row = {k: i for i, k in enumerate(f["keys"].tolist())}
            X = f["X"][[row[k] for k in z["keys"].tolist()]].astype(np.float32)
        p_v = served.probabilities(X)[:, 0]
        if np.max(np.abs(p_v - z["p_dr_screening"])) > TOLERANCE:
            raise ValueError(f"{name} : la tête servie ne redonne pas les scores publiés")
        out[name] = (X, (z["grade"] >= 1).astype(int), p_v)
    table, _, test = jichi_split(jichi_root)
    X = embeddings(table, "green", JICHI_GREEN)[test].astype(np.float32)
    part = table[test].reset_index(drop=True)
    p_v = served.probabilities(X)[:, 0]
    published = json.loads(Path("results/valeur_ajoutee.json").read_text(encoding="utf-8"))["auroc"]["V"]["value"]
    people = patients_of(part, p_v)
    if abs(roc_auc_score(people["grade"] >= 1, people["score_mean"]) - published) > 1e-9:
        raise ValueError("Jichi : la tête servie ne redonne pas l'AUROC publiée le 20 décembre")
    out["jichi_test"] = (X, (part["grade"].to_numpy() >= 1).astype(int), p_v)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rfmid-root", type=Path, default=Path("data/raw/rfmid"))
    parser.add_argument("--jichi-root", type=Path, default=Path("data/raw/jichi"))
    args = parser.parse_args()
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique")
    # Tout ce qui ne mesure rien est préparé et contrôlé avant la réservation.
    served = load_served_head(SCREENING_HEAD, file_fingerprint(CHECKPOINTS["green"]), SCREENING_THRESHOLDS)
    X, y, X_val, y_val = training_data(args.rfmid_root)
    bases = development_bases(served, args.jichi_root)
    with single_run(RESULT) as save:
        selection = select(X, y, X_val, y_val)
        chosen = selection["chosen"]
        head, val_auroc, epoch = train_mlp(X, y, X_val, y_val, **chosen, seed=FINAL_SEED)
        p_val = scores(head, X_val)
        threshold = choose_threshold(y_val.astype(int), p_val, "sensitivity", TARGET)
        measured = {name: compare(yb, p_v, scores(head, Xb)) for name, (Xb, yb, p_v) in bases.items()}
        met = rule_met(measured)
        state = head.state_dict()
        artifact = {
            "state_dict": state,
            "architecture": {"type": "mlp", "hidden": chosen["hidden"], "dropout": chosen["dropout"]},
            "class_names": ["DR"],
            "backbone": "green",
            "threshold_sensitivity": threshold,
            "plan": PLAN,
        }
        if met:  # la tête n'est gardée que si elle passe à l'étape 2
            torch.save(artifact, HEAD_OUT)
        save(
            {
                "plan": PLAN,
                "status": "exploratoire : bases déjà lues, aucune preuve",
                "run": run_info(),
                "selection": selection,
                "final": {
                    "seed": FINAL_SEED,
                    "epoch": epoch,
                    "validation_auroc": val_auroc,
                    "served_validation_auroc": float(roc_auc_score(y_val, served.probabilities(X_val)[:, 0])),
                    "threshold_sensitivity": float(threshold),
                    "head_sha256": head_sha256(state),
                },
                "bases": measured,
                "mean_auroc_gain": float(np.mean([b["auroc"]["B1_minus_V"] for b in measured.values()])),
                "rule": f"gain moyen d'AUROC ≥ +{GAIN}",
                "rule_met": met,
                "head_file": str(HEAD_OUT) if met else None,
            }
        )
    print(json.dumps({k: v["auroc"] for k, v in measured.items()}, indent=1))
    print("règle atteinte :", met)


if __name__ == "__main__":
    main()
