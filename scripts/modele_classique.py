#!/usr/bin/env python3
"""Modèle classique K1 du plan `docs/plans/valeur_ajoutee.md` : ConvNeXt-Tiny réentraîné (GPU).

Configuration fixée avant tout calcul, sans recherche de réglages pour K1 :
- ConvNeXt-Tiny préentraîné sur ImageNet (22k puis 1k), une sortie « toute rétinopathie », tous les
  poids appris ;
- mêmes images que la tête servie : entraînement RFMiD et 80 % d'EyePACS (même coupe par patient que
  `scripts/dr_screening_sensitivity.py`) ; `crop-mask`, 392 px ;
- AdamW, taux 1e-4, weight decay 0,05, mini-batchs de 16, une époque de montée puis décroissance
  cosinus, mêmes augmentations que `scripts/finetune_retfound.py`, graine 42 ;
- 10 époques ; l'époque retenue est celle de la meilleure AUROC sur les 20 % restants d'EyePACS.

Aucune image de Jichi n'est lue ici. `train` sert aussi au réentraînement local K2.

    python scripts/modele_classique.py --rfmid-root <RFMiD> --eyepacs-root <EyePACS> --out-dir embeddings/k1_k3

Le dossier de sortie doit être neuf et ignoré par Git : il reçoit des identifiants EyePACS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.finetune_retfound import predict, preload  # noqa: E402
from src.data.eyepacs_dataset import EyePACSDataset  # noqa: E402
from src.data.fundus_preprocess import PREPROCESS_VERSION, common_mask  # noqa: E402
from src.data.rfmid_dataset import RFMiDDataset  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.finetune import augment_batch, cosine_with_warmup  # noqa: E402
from src.models.retfound_backbone import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

ARCHITECTURE = "convnext_tiny.fb_in22k_ft_in1k"
IMAGE_SIZE, SEED = 392, 42
EPOCHS, LEARNING_RATE, WEIGHT_DECAY, BATCH = 10, 1e-4, 0.05, 16
EXPECTED = {"rfmid": 1920, "eyepacs": 5000}
TRAINING_VARIANT = (
    "v2 (22 déc. 2026) : graine fixée avant la construction du réseau ; "
    "chaque image vue une fois par époque, dernier lot incomplet compris"
)
SERVED_SPLIT = "1c7b9069ddac3437"  # empreinte des positions de validation EyePACS de la tête servie


class Classic(nn.Module):
    """Réseau timm à une sortie ; reçoit des images dans [0, 1]."""

    def __init__(self, architecture: str = ARCHITECTURE, pretrained: bool = False):
        super().__init__()
        self.net = timm.create_model(architecture, pretrained=pretrained, num_classes=1)
        self.register_buffer("mean", IMAGENET_MEAN.reshape(1, 3, 1, 1).clone())
        self.register_buffer("std", IMAGENET_STD.reshape(1, 3, 1, 1).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)


def build(seed: int, architecture: str = ARCHITECTURE, pretrained: bool = False) -> Classic:
    """Construit le réseau après avoir fixé la graine : la tête initiale est reproductible."""
    torch.manual_seed(seed)
    return Classic(architecture, pretrained=pretrained)


def train(
    model: nn.Module,
    images: torch.Tensor,
    y: np.ndarray,
    *,
    lr: float,
    epochs: int,
    seed: int,
    device: str,
    batch_size: int = BATCH,
    after_epoch: Callable[[int, float], None] | None = None,
) -> nn.Module:
    """Réentraîne tout le réseau ; `images` en uint8 (N, 3, H, W), `y` binaire."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    mask = torch.from_numpy(common_mask(images.shape[-1]))
    labels = torch.as_tensor(np.asarray(y, dtype=np.float32))[:, None]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    cuda = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    criterion = nn.BCEWithLogitsLoss()
    steps = math.ceil(len(images) / batch_size)  # le dernier lot, incomplet, est gardé
    for epoch in range(epochs):
        model.train()
        order, losses = torch.randperm(len(images), generator=generator), []
        for i in range(steps):
            index = order[i * batch_size : (i + 1) * batch_size]
            batch = augment_batch(images[index].float() / 255, mask, generator).to(device)
            for group in optimizer.param_groups:
                group["lr"] = lr * cosine_with_warmup(epoch * steps + i, epochs * steps, steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                loss = criterion(model(batch).float(), labels[index].to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        if after_epoch:
            after_epoch(epoch + 1, float(np.mean(losses)))
    return model.eval()


def eyepacs_split(y: np.ndarray, groups: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Même coupe 80/20 par patient que l'apprentissage de la tête servie.

    Elle dépend de la version de scikit-learn (1.9.1) et du type des numéros de patients : des textes
    donneraient une autre coupe que des entiers. D'où la conversion, et `check_split`.
    """
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    return next(splitter.split(np.zeros((len(y), 1)), y, groups=[int(g) for g in groups]))


def check_split(held: np.ndarray) -> None:
    found = hashlib.sha256(np.asarray(held, dtype="<i8").tobytes()).hexdigest()[:16]
    if found != SERVED_SPLIT:
        raise ValueError(f"coupe d'EyePACS {found} au lieu de {SERVED_SPLIT} : scikit-learn 1.9.1 est nécessaire")


OUTPUTS = ("k1_convnext_tiny.pt", "k1_eyepacs_validation.npz", "k1.json")


def check_out_dir(out_dir: Path) -> None:
    """Avant tout apprentissage : dossier sans sortie d'un calcul précédent, et jamais suivi par Git."""
    reused = [name for name in OUTPUTS if (out_dir / name).exists()]
    if reused:
        raise SystemExit(f"{out_dir} contient déjà {reused} : choisir un dossier neuf")
    folder = out_dir.resolve()
    repo = next((d for d in (folder, *folder.parents) if (d / ".git").exists()), None)
    if repo is None:
        return  # hors de tout dépôt Git : rien ne peut être commité
    probes = [str(folder / name) for name in OUTPUTS]
    try:  # dans un dépôt : chaque sortie doit être ignorée ; toute erreur de Git refuse
        ignored = subprocess.run(["git", "check-ignore", *probes], cwd=repo, capture_output=True, text=True)
    except OSError as error:
        raise SystemExit(f"{out_dir} est dans un dépôt Git, mais Git ne répond pas ({error})") from error
    if ignored.returncode != 0 or len(ignored.stdout.splitlines()) < len(probes):
        raise SystemExit(f"{out_dir} n'est pas ignoré par Git : identifiants EyePACS, choisir embeddings/k1_k3")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rfmid-root", type=Path, required=True)
    parser.add_argument("--eyepacs-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    check_out_dir(args.out_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.time()

    rfmid = RFMiDDataset(args.rfmid_root, split="train", image_size=IMAGE_SIZE, preprocess="crop-mask")
    eyepacs = EyePACSDataset(args.eyepacs_root, image_size=IMAGE_SIZE)
    if {"rfmid": len(rfmid), "eyepacs": len(eyepacs)} != EXPECTED:
        raise ValueError(f"{len(rfmid)} images RFMiD et {len(eyepacs)} EyePACS : attendu {EXPECTED}")
    y_eye = eyepacs.df["any_dr"].to_numpy(np.float32)
    fit, held = eyepacs_split(y_eye, eyepacs.groups)
    check_split(held)  # avant tout calcul

    X_rf, _ = preload(rfmid, args.workers)
    X_eye, _ = preload(eyepacs, args.workers)
    X = torch.cat([X_rf, X_eye[fit]])
    y = np.concatenate([rfmid.df["DR"].to_numpy(np.float32), y_eye[fit]])
    print(f"{len(X)} images d'apprentissage, {len(held)} de validation, en {time.time() - start:.0f} s", flush=True)

    model = build(SEED, pretrained=True).to(device)
    history: list[dict] = []
    best: dict = {"auroc": -1.0}

    def after_epoch(epoch: int, loss: float) -> None:
        auroc = float(roc_auc_score(y_eye[held], predict(model, X_eye[held], device)[:, 0]))
        history.append({"epoch": epoch, "loss": loss, "validation_auroc": auroc})
        print(f"époque {epoch:2d} | perte {loss:.4f} | AUROC {auroc:.4f} | {time.time() - start:.0f} s", flush=True)
        if auroc > best["auroc"]:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best.update(auroc=auroc, epoch=epoch, state=state)

    train(model, X, y, lr=LEARNING_RATE, epochs=EPOCHS, seed=SEED, device=device, after_epoch=after_epoch)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    contract = {
        "architecture": ARCHITECTURE,
        "image_size": IMAGE_SIZE,
        "preprocess": "crop-mask",
        "preprocess_version": PREPROCESS_VERSION,
        "training_variant": TRAINING_VARIANT,
        "best_epoch": best["epoch"],
    }
    torch.save({"state_dict": best["state"], **contract}, args.out_dir / "k1_convnext_tiny.pt")
    model.load_state_dict(best["state"])
    p = predict(model, X_eye[held], device)[:, 0]
    keys = np.array(eyepacs.image_keys)[held]
    np.savez(args.out_dir / "k1_eyepacs_validation.npz", keys=keys, p=p)  # reste local : identifiants EyePACS
    report = {
        "run": run_info(),
        **contract,
        "training_images": len(X),
        "validation_images": len(held),
        "config": {"epochs": EPOCHS, "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "batch": BATCH, "seed": SEED},
        "history": history,
        "duration_s": round(time.time() - start),
    }
    (args.out_dir / "k1.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"époque retenue {best['epoch']}, AUROC de validation {best['auroc']:.4f}")


if __name__ == "__main__":
    main()
