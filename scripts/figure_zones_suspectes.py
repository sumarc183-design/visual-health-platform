#!/usr/bin/env python3
"""Figure du README : la carte « zones suspectes » servie, face aux masques d'experts d'IDRiD.

Pour quatre images du lot de test officiel de la segmentation IDRiD (tirées au hasard, graine 0,
comme l'ancienne planche d'occlusion) : l'image préparée, les masques d'experts (légende des
couleurs) et la carte servie avec le dépistage K1, telle que la démo l'affiche. La carte est
calculée par RETFound-Green, à part du score de K1. Aucune mesure n'est tirée de cette figure :
c'est une illustration ; les mesures de localisation sont dans docs/RESULTATS.md.

Exemple :
    python scripts/figure_zones_suspectes.py --idrid-root data/raw/idrid_segmentation \\
        --out docs/images/zones_suspectes_idrid.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.idrid_dataset import IDRiDSegmentation  # noqa: E402
from src.explainability.lesion_cells import LESION_MODEL, LesionCells, coloured_cells  # noqa: E402
from src.pipeline import registry  # noqa: E402
from src.pipeline.inference import Predictor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Disque optique en bleu : le cyan est réservé à la carte servie, comme dans la démo.
COLOURS = {
    "OD": ((0.25, 0.45, 1.0), "disque optique (structure normale)"),
    "MA": ((0.0, 0.9, 0.0), "microanévrismes"),
    "HE": ((1.0, 0.0, 0.0), "hémorragies"),
    "EX": ((1.0, 1.0, 0.0), "exsudats durs"),
    "SE": ((1.0, 0.0, 1.0), "nodules cotonneux"),
}


def french(x: float, digits: int) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--idrid-root", type=Path, required=True, help="Segmentation IDRiD (A. Segmentation)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    entry = registry.REGISTRY["dr_screening"]
    predictor = Predictor(
        ROOT / entry.head, ROOT / entry.checkpoint, ROOT / entry.thresholds, policy=entry.policy, device="cpu"
    )
    if predictor.preprocess != "crop-mask":
        raise ValueError(f"prétraitement {predictor.preprocess!r} : les masques d'experts ne seraient pas alignés")
    predictor.attach_lesion_tokens(ROOT / registry.GREEN_CHECKPOINT)
    lesions = LesionCells(ROOT / LESION_MODEL)

    dataset = IDRiDSegmentation(args.idrid_root, split="test", image_size=predictor.image_size)
    picks = np.random.default_rng(args.seed).choice(len(dataset), args.count, replace=False)
    fig, axes = plt.subplots(args.count, 3, figsize=(9.6, 3.3 * args.count + 0.8), squeeze=False)
    for row, i in zip(axes, picks, strict=True):
        path = dataset.image_path(int(i))
        prediction = predictor.predict(path)
        tokens, prepared = predictor.patch_tokens(path)
        if not np.allclose(prepared.numpy(), dataset.image(int(i)).numpy(), atol=1e-4):
            raise ValueError(f"{path.name} : image préparée différente de celle des masques")
        image = prepared.permute(1, 2, 0).numpy().astype(np.float64)
        show = any(f["decision"] == "positif" for f in prediction.findings.values())
        cells = coloured_cells(prepared, lesions.probabilities(tokens), lesions.floor, show)
        step = image.shape[0] // cells.shape[0]
        mask = np.kron(cells, np.ones((step, step), dtype=bool))
        served = np.where(mask[..., None], 0.5 * image + 0.5 * np.array([0.0, 1.0, 1.0]), 0.35 * image)

        experts = image.copy()
        for key, (colour, _) in COLOURS.items():
            experts[dataset.masks(int(i))[key] > 0.5] = colour

        finding = prediction.findings["DR"]
        decision = "à examiner" if finding["decision"] == "positif" else finding["decision"]
        row[0].imshow(image)
        row[0].set_title(f"{path.stem}", fontsize=10)
        row[1].imshow(experts)
        row[1].set_title("Masques d'experts", fontsize=10)
        row[2].imshow(np.clip(served, 0, 1))
        row[2].set_title(
            f"Zones suspectes (cyan) · K1 : {decision}\nscore {french(finding['probability'], 3)}, "
            f"seuil {french(finding['threshold'], 4)}",
            fontsize=10,
        )
        for ax in row:
            ax.axis("off")
    handles = [Patch(color=colour, label=label) for colour, label in COLOURS.values()]
    handles.append(Patch(color=(0.0, 1.0, 1.0), label="zones suspectes de la carte servie"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    plt.close(fig)
    print(f"Figure : {args.out}")


if __name__ == "__main__":
    main()
