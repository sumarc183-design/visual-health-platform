#!/usr/bin/env python3
"""Relecture à l'œil de l'échantillon DDR : cartes d'occlusion du détecteur de qualité (local, CPU).

Seconde lecture. Pour chaque rétine extraite sur Kaggle (`scripts/quality_ddr_kaggle_extras.py`) :
1. embedding DINOv2-B recalculé en local et comparé au cache DDR calculé sur Kaggle (même
   préparation, mêmes poids : l'écart doit rester sous 1e-3 en cosinus) ;
2. carte d'occlusion du logit du détecteur (zones dont le masquage fait le plus baisser le
   score « qualité insuffisante »), mêmes réglages que `predict.py --explain` (patch 32 px,
   pas 16 px à 224 px) et part de l'effet hors du champ rétinien ;
3. planche image | zones en cyan, nommée par catégorie, stade et score.

Les planches restent en local (images DDR, CC BY-NC-SA) : `reports/ddr_quality_review/`,
non versionné. Le tableau des mesures (`index.csv`) sert à la relecture écrite.

Exemple :
    python scripts/quality_ddr_review.py --review-dir work/review
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.quality_ddr_embeddings import EXPECTED_TENSOR_DIGEST, tensor_digest  # noqa: E402
from scripts.quality_ddr_kaggle_extras import review_name  # noqa: E402
from scripts.quality_ddr_validation import DDR_CACHE, DETECTOR, Detector, load_cache  # noqa: E402
from src.explainability.occlusion import fundus_mask, occlusion_map, outside_share, overlay  # noqa: E402
from src.models.retfound_backbone import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.models.timm_backbones import DINOV2_IMAGE_SIZE, DINOv2Backbone  # noqa: E402

PATCH, STRIDE = DINOV2_IMAGE_SIZE // 7, DINOV2_IMAGE_SIZE // 14


class QualityLogit(nn.Module):
    """Images dans [0, 1] (224 px) -> logit du détecteur de qualité archivé."""

    def __init__(self, backbone: nn.Module, detector: Detector):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.as_tensor(detector.mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(detector.scale, dtype=torch.float32))
        self.register_buffer("coef", torch.as_tensor(detector.coef, dtype=torch.float32))
        self.intercept = detector.intercept

    @torch.no_grad()
    def embed(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone((images - IMAGENET_MEAN) / IMAGENET_STD)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        z = ((self.embed(images) - self.mean) / self.scale) @ self.coef + self.intercept
        return z[:, None]


def image_tensor(path: Path) -> torch.Tensor:
    retina = np.asarray(Image.open(path).convert("RGB"))
    small = cv2.resize(retina, (DINOV2_IMAGE_SIZE, DINOV2_IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(small).permute(2, 0, 1).float() / 255.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--sample", type=Path, default=Path("results/quality_ddr_review_sample.csv"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--checkpoint", type=Path, default=Path("third_party/dinov2/dinov2_vitb14_timm.pth"))
    parser.add_argument("--out", type=Path, default=Path("reports/ddr_quality_review"))
    args = parser.parse_args()

    if tensor_digest(args.checkpoint) != EXPECTED_TENSOR_DIGEST:
        raise SystemExit("poids DINOv2-B différents de ceux du détecteur")
    sample = pd.read_csv(args.sample)
    labels = pd.read_csv(args.embeddings / "quality_ddr_labels.csv").set_index("key")
    cached, _ = load_cache(args.embeddings / "quality_ddr_dinov2_vitb14.npz", list(sample["key"]), DDR_CACHE)
    detector = Detector(DETECTOR)
    model = QualityLogit(DINOv2Backbone(args.checkpoint), detector).eval()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, (key, category) in enumerate(zip(sample["key"], sample["category"], strict=True)):
        image = image_tensor(args.review_dir / review_name(key))
        local = model.embed(image[None])[0].numpy()
        cosine = float(local @ cached[i] / (np.linalg.norm(local) * np.linalg.norm(cached[i])))
        if cosine < 1 - 1e-3:
            raise ValueError(f"{key} : embedding local ≠ cache Kaggle (cosinus {cosine:.6f})")
        heat, logit = occlusion_map(model, image, 0, patch=PATCH, stride=STRIDE, batch_size=16)
        score = float(1 / (1 + np.exp(-logit)))
        level = int(labels.loc[key, "level"])
        name = f"{category}__stade{level}__{score:.4f}__{review_name(key)}"
        Image.fromarray(overlay(image, heat)).save(args.out / name)
        rows.append(
            {
                "key": key,
                "category": category,
                "level": level,
                "score": score,
                "score_from_cache": float(detector(cached[i : i + 1])[0]),
                "cosine_local_vs_cache": cosine,
                "outside_retina_share": outside_share(heat, fundus_mask(image).numpy()),
                "board": name,
            }
        )
        print(f"{i + 1}/{len(sample)} {category} stade {level} score {score:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(args.out / "index.csv", index=False, lineterminator="\n")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
