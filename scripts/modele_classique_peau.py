#!/usr/bin/env python3
"""Modèle classique KP1 du plan `docs/plans/valeur_ajoutee_peau.md` : ConvNeXt-Tiny réentraîné (GPU).

Recette de K1 (`scripts/modele_classique.py`), fixée avant tout calcul, sans recherche de réglages :
- ConvNeXt-Tiny préentraîné sur ImageNet (22k puis 1k), 8 sorties (classes d'ISIC 2019), tous les
  poids appris ; entropie croisée binaire par classe, comme la tête servie ;
- exactement les images d'apprentissage de la tête servie (`ISIC2019Dataset(..., "train")`, découpage
  vérifié par empreinte avant tout calcul), transformation de la tête servie, 224 px ;
- AdamW, taux 1e-4, weight decay 0,05, mini-batchs de 16, une époque de montée puis décroissance
  cosinus, augmentations de K1 sans masque de fond d'œil (`augment_batch(..., None, ...)`), graine 42 ;
- 10 époques ; l'époque retenue est celle de la meilleure AUROC macro sur la validation ISIC 2019.

Aucune image de DERM12345 ni du test ISIC 2019 n'est lue ici.

    python scripts/modele_classique_peau.py --isic-root <ISIC 2019> --out-dir <dossier neuf>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dermatology_analysis import ImageList  # noqa: E402
from scripts.finetune_retfound import predict, preload  # noqa: E402
from scripts.modele_classique import BATCH, EPOCHS, LEARNING_RATE, SEED, WEIGHT_DECAY  # noqa: E402
from scripts.panderm_snapshot import digest  # noqa: E402
from src.data.isic_dataset import CLASS_NAMES, SKIN_TRANSFORM, ISIC2019Dataset  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.finetune import augment_batch, cosine_with_warmup  # noqa: E402
from src.models.retfound_backbone import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

ARCHITECTURE = "convnext_tiny.fb_in22k_ft_in1k"
IMAGE_SIZE = 224
# Découpage de la tête servie (`results/panderm_inputs.json`, 19 nov.) : clés et étiquettes.
SERVED_SPLIT = {
    "train": {"keys": "ea6ef312ff4cbd3d", "targets": "ba7be323c2b142b1", "n": 21712},
    "val": {"keys": "228965e213a54a9e", "targets": "a2241fb4c894a839", "n": 3619},
}
OUTPUTS = ("kp1_convnext_tiny.pt", "kp1_isic2019_validation.npz", "kp1.json")


class ClassicSkin(nn.Module):
    """Réseau timm à 8 sorties ; reçoit des images dans [0, 1]."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.net = timm.create_model(ARCHITECTURE, pretrained=pretrained, num_classes=len(CLASS_NAMES))
        self.register_buffer("mean", IMAGENET_MEAN.reshape(1, 3, 1, 1).clone())
        self.register_buffer("std", IMAGENET_STD.reshape(1, 3, 1, 1).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)


def check_split(root: Path) -> None:
    """Avant tout calcul : mêmes images et mêmes étiquettes que la tête servie."""
    for split, expected in SERVED_SPLIT.items():
        found = ImageList(root, split)
        got = {"keys": digest(found.keys), "targets": digest(found.targets), "n": len(found.keys)}
        if got != expected:
            raise ValueError(f"découpage {split} {got} au lieu de {expected} : CSV ISIC 2019 différents ?")


def macro_auroc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([roc_auc_score(y[:, c], p[:, c]) for c in range(y.shape[1])]))


def train(model: nn.Module, images: torch.Tensor, y: np.ndarray, *, device: str, after_epoch) -> nn.Module:
    """Boucle de K1, sans masque de fond d'œil ; `images` en uint8 (N, 3, H, W), `y` (N, 8)."""
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    labels = torch.as_tensor(np.asarray(y, dtype=np.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    cuda = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    criterion = nn.BCEWithLogitsLoss()
    steps = math.ceil(len(images) / BATCH)  # le dernier lot, incomplet, est gardé
    for epoch in range(EPOCHS):
        model.train()
        order, losses = torch.randperm(len(images), generator=generator), []
        for i in range(steps):
            index = order[i * BATCH : (i + 1) * BATCH]
            batch = augment_batch(images[index].float() / 255, None, generator).to(device)
            for group in optimizer.param_groups:
                group["lr"] = LEARNING_RATE * cosine_with_warmup(epoch * steps + i, EPOCHS * steps, steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                loss = criterion(model(batch).float(), labels[index].to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        after_epoch(epoch + 1, float(np.mean(losses)))
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isic-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    reused = [name for name in OUTPUTS if (args.out_dir / name).exists()]
    if reused:
        raise SystemExit(f"{args.out_dir} contient déjà {reused} : choisir un dossier neuf")
    check_split(args.isic_root)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.time()

    fit = ISIC2019Dataset(args.isic_root, "train", image_size=IMAGE_SIZE)
    val = ISIC2019Dataset(args.isic_root, "val", image_size=IMAGE_SIZE)
    X, y = preload(fit, args.workers)
    X_val, y_val = preload(val, args.workers)
    y, y_val = y.numpy(), y_val.numpy()
    print(f"{len(X)} images d'apprentissage, {len(X_val)} de validation, en {time.time() - start:.0f} s", flush=True)

    torch.manual_seed(SEED)  # tête initiale reproductible
    model = ClassicSkin(pretrained=True).to(device)
    history: list[dict] = []
    best: dict = {"auroc": -1.0}

    def after_epoch(epoch: int, loss: float) -> None:
        auroc = macro_auroc(y_val, predict(model, X_val, device))
        history.append({"epoch": epoch, "loss": loss, "validation_macro_auroc": auroc})
        print(
            f"époque {epoch:2d} | perte {loss:.4f} | AUROC macro {auroc:.4f} | {time.time() - start:.0f} s", flush=True
        )
        if auroc > best["auroc"]:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best.update(auroc=auroc, epoch=epoch, state=state)

    train(model, X, y, device=device, after_epoch=after_epoch)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    contract = {
        "architecture": ARCHITECTURE,
        "image_size": IMAGE_SIZE,
        "transform": SKIN_TRANSFORM,
        "class_names": CLASS_NAMES,
        "best_epoch": best["epoch"],
    }
    torch.save({"state_dict": best["state"], **contract}, args.out_dir / "kp1_convnext_tiny.pt")
    model.load_state_dict(best["state"])
    np.savez(
        args.out_dir / "kp1_isic2019_validation.npz", keys=np.array(val.image_keys), p=predict(model, X_val, device)
    )
    report = {
        "run": run_info(),
        **contract,
        "training_images": len(X),
        "validation_images": len(X_val),
        "config": {"epochs": EPOCHS, "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "batch": BATCH, "seed": SEED},
        "history": history,
        "duration_s": round(time.time() - start),
    }
    (args.out_dir / "kp1.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"époque retenue {best['epoch']}, AUROC macro de validation {best['auroc']:.4f}")


if __name__ == "__main__":
    main()
