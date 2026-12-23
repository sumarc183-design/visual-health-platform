#!/usr/bin/env python3
"""G du plan `docs/plans/adaptation_green.md` : RETFound-Green entièrement adapté au dépistage (GPU).

Configuration fixée avant tout calcul :
- RETFound-Green (ViT-S/14, 392 px), tous les poids appris ; une sortie « toute rétinopathie »
  initialisée par la tête servie (`heads/dr_screening_green_head.pt`) : avant apprentissage, G donne
  les scores de V ;
- mêmes images que V et K1 : RFMiD « train » et 80 % d'EyePACS (coupe par patient vérifiée par
  empreinte), `crop-mask`, 392 px ;
- recette de K1 (`scripts/modele_classique.py`, fonction `train`) : AdamW, weight decay 0,05, lots de
  16, une époque de montée puis décroissance cosinus, mêmes augmentations, 10 époques, graine 42 ;
- taux 1e-5, 3e-5 ou 1e-4 ; couple (taux, époque) retenu : meilleure AUROC sur les 20 % restants
  d'EyePACS (998 images). Seuil : sensibilité 0,90 sur cette même validation, comme pour V.

Aucune image externe (Messidor-2, DeepDRiD, IDRiD, FDR26, Jichi, BRSET) n'est lue ici.

    python scripts/green_adapte.py --rfmid-root <RFMiD> --eyepacs-root <EyePACS> \\
        --green third_party/retfound_green/retfoundgreen_statedict.pth --out-dir <dossier neuf>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.finetune_retfound import predict, preload  # noqa: E402
from scripts.modele_classique import EPOCHS, EXPECTED, SEED, check_split, eyepacs_split, train  # noqa: E402
from src.data.eyepacs_dataset import EyePACSDataset  # noqa: E402
from src.data.fundus_preprocess import PREPROCESS_VERSION  # noqa: E402
from src.data.rfmid_dataset import RFMiDDataset  # noqa: E402
from src.eval.decision import choose_threshold  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.embedding_cache import KNOWN_CHECKPOINTS, file_fingerprint  # noqa: E402
from src.models.retfound_green import (  # noqa: E402
    GREEN_EMBEDDING_DIM,
    GREEN_IMAGE_SIZE,
    GREEN_MEAN,
    GREEN_STD,
    RETFoundGreenBackbone,  # noqa: E402
)

SERVED_HEAD = Path("heads/dr_screening_green_head.pt")
RATES = (1e-5, 3e-5, 1e-4)  # fixés par le plan
TARGET = 0.90
OUTPUTS = ("g_green_adapte.pt", "g_eyepacs_validation.npz", "g.json")


class GreenAdapted(nn.Module):
    """RETFound-Green et une sortie linéaire, tous deux appris ; reçoit des images dans [0, 1]."""

    def __init__(self, green: Path, head: Path = SERVED_HEAD):
        super().__init__()
        self.net = RETFoundGreenBackbone(green).backbone  # réseau timm seul : plus figé
        for param in self.net.parameters():
            param.requires_grad = True
        state = torch.load(head, map_location="cpu", weights_only=True)["state_dict"]
        self.fc = nn.Linear(GREEN_EMBEDDING_DIM, 1)
        self.fc.load_state_dict({"weight": state["fc.weight"], "bias": state["fc.bias"]})
        self.register_buffer("mean", GREEN_MEAN.clone())
        self.register_buffer("std", GREEN_STD.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.net((x - self.mean) / self.std))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rfmid-root", type=Path, required=True)
    parser.add_argument("--eyepacs-root", type=Path, required=True)
    parser.add_argument("--green", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} n'est pas vide : choisir un dossier neuf")
    if file_fingerprint(args.green) != KNOWN_CHECKPOINTS["green"]:
        raise ValueError("poids RETFound-Green différents de ceux de la tête servie")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.time()

    rfmid = RFMiDDataset(args.rfmid_root, split="train", image_size=GREEN_IMAGE_SIZE, preprocess="crop-mask")
    eyepacs = EyePACSDataset(args.eyepacs_root, image_size=GREEN_IMAGE_SIZE)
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

    history: list[dict] = []
    best: dict = {"auroc": -1.0}
    initial = None
    for lr in RATES:
        model = GreenAdapted(args.green).to(device)
        if initial is None:  # contrôle : avant apprentissage, G est V
            initial = float(roc_auc_score(y_eye[held], predict(model, X_eye[held], device)[:, 0]))
            print(f"AUROC de validation avant apprentissage (= V) : {initial:.4f}", flush=True)

        def after_epoch(epoch: int, loss: float, lr: float = lr, model: nn.Module = model) -> None:
            auroc = float(roc_auc_score(y_eye[held], predict(model, X_eye[held], device)[:, 0]))
            history.append({"lr": lr, "epoch": epoch, "loss": loss, "validation_auroc": auroc})
            print(
                f"taux {lr:g} | époque {epoch:2d} | perte {loss:.4f} | AUROC {auroc:.4f} | {time.time() - start:.0f} s",
                flush=True,
            )
            if auroc > best["auroc"]:
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best.update(auroc=auroc, lr=lr, epoch=epoch, state=state)

        train(model, X, y, lr=lr, epochs=EPOCHS, seed=SEED, device=device, after_epoch=after_epoch)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    model = GreenAdapted(args.green).to(device)
    model.load_state_dict(best["state"])
    p = predict(model, X_eye[held], device)[:, 0]
    threshold = choose_threshold(y_eye[held].astype(int), p, "sensitivity", TARGET)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    contract = {
        "backbone": "green",
        "checkpoint_sha256": KNOWN_CHECKPOINTS["green"],
        "image_size": GREEN_IMAGE_SIZE,
        "preprocess": "crop-mask",
        "preprocess_version": PREPROCESS_VERSION,
        "lr": best["lr"],
        "best_epoch": best["epoch"],
        "threshold": threshold,
    }
    torch.save({"state_dict": best["state"], **contract}, args.out_dir / "g_green_adapte.pt")
    keys = np.array(eyepacs.image_keys)[held]
    np.savez(args.out_dir / "g_eyepacs_validation.npz", keys=keys, p=p)  # reste local : identifiants EyePACS
    report = {
        "run": run_info(),
        **contract,
        "validation_auroc_before_training_V": initial,
        "validation_auroc": best["auroc"],
        "training_images": len(X),
        "validation_images": len(held),
        "rates": list(RATES),
        "history": history,
        "duration_s": round(time.time() - start),
    }
    (args.out_dir / "g.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"retenu : taux {best['lr']:g}, époque {best['epoch']}, AUROC {best['auroc']:.4f}, seuil {threshold:.4f}")


if __name__ == "__main__":
    main()
