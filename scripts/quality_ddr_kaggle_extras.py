#!/usr/bin/env python3
"""Sur Kaggle (images DDR) : contrôle qualité actuel de `predict.py` sur les 13 673 images,
et rétines de l'échantillon à relire (seconde lecture de la validation qualité).

1. `check_fundus_file` (flou mesuré sur la rétine, seuil 4,16 ; résolution) sur chaque
   image → `quality_ddr_current_check.csv` (clé, score de flou, utilisable, motifs). Sert à
   comparer le détecteur proposé au contrôle déjà servi, sur les mêmes images.
2. Rétines (`crop-mask` 512 px, exactement l'entrée du détecteur avant réduction) des images
   de `results/quality_ddr_review_sample.csv`, en PNG sans perte → `review/`.

Exemple (Kaggle) :
    python scripts/quality_ddr_kaggle_extras.py --ddr-root /kaggle/input/.../DDR-dataset --out work
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.quality_learned_detector import retina  # noqa: E402
from src.data.ddr_dataset import read_grades  # noqa: E402
from src.pipeline.quality_control import DEFAULT_BLUR_THRESHOLD, check_fundus_file  # noqa: E402


def review_name(key: str) -> str:
    return key.replace("/", "__").rsplit(".", 1)[0] + ".png"


def _check(item: tuple[str, str]) -> dict:
    key, path = item
    r = check_fundus_file(path, blur_threshold=DEFAULT_BLUR_THRESHOLD)
    return {"key": key, "blur_score": r.blur_score, "usable": int(r.is_usable), "reasons": " ; ".join(r.reasons)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ddr-root", type=Path, required=True)
    parser.add_argument("--sample", type=Path, default=Path("results/quality_ddr_review_sample.csv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    df = read_grades(args.ddr_root)
    df["key"] = "ddr/" + df["split"] + "/" + df["image"]
    paths = {
        k: str(args.ddr_root / "DR_grading" / s / i)
        for k, s, i in zip(df["key"], df["split"], df["image"], strict=True)
    }
    if len(paths) != 13673:
        raise ValueError(f"{len(paths)} images DDR au lieu de 13 673")

    args.out.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        rows = pool.map(_check, list(paths.items()), chunksize=64)
    pd.DataFrame(rows).to_csv(args.out / "quality_ddr_current_check.csv", index=False, lineterminator="\n")
    print(f"contrôle actuel : {len(rows)} images, {sum(r['usable'] == 0 for r in rows)} refusées", flush=True)

    sample = pd.read_csv(args.sample)
    review = args.out / "review"
    review.mkdir(exist_ok=True)
    for key in sample["key"]:
        Image.fromarray(retina(Path(paths[key]))).save(review / review_name(key))
    print(f"{len(sample)} rétines -> {review}")


if __name__ == "__main__":
    main()
