"""Cartes de `--explain` : segmentation par case contre occlusion, sur données synthétiques."""

import numpy as np

from scripts.cartes_explain import compare, segmentation_maps
from scripts.localization_analysis import SIZE
from scripts.occlusion_externe import MAP_SIZE

GRID, DIM = 8, 6


def _masks(rng, n):
    """Lésions sur des cases aléatoires de la grille ; une image sur cinq sans lésion."""
    masks, cells = [], []
    for i in range(n):
        c = np.zeros((GRID, GRID), bool)
        if i % 5:
            y, x = rng.integers(2, 6, 2)
            c[y, x] = c[y, x - 1] = True
        full = np.kron(c, np.ones((SIZE // GRID,) * 2)) > 0
        empty = np.zeros_like(full)
        masks.append({"MA": full, "HE": empty, "EX": empty, "SE": empty})
        cells.append(c)
    return masks, np.stack(cells)


def _tokens(rng, cells):
    """Tokens dont une dimension signale la lésion."""
    tokens = rng.normal(0, 1, (len(cells), GRID * GRID, DIM)).astype(np.float32)
    tokens[:, :, 0] += 3 * cells.reshape(len(cells), -1)
    return tokens


def test_segmentation_follows_lesions_on_new_images():
    rng = np.random.default_rng(0)
    train_masks, train_cells = _masks(rng, 20)
    masks, cells = _masks(rng, 15)
    maps = segmentation_maps(_tokens(rng, train_cells), train_masks, _tokens(rng, cells))
    assert maps.shape == (15, SIZE, SIZE)
    blind = rng.normal(0, 0.1, (15, MAP_SIZE, MAP_SIZE)).astype(np.float32)
    out = compare(maps, blind, masks)
    assert out["lesions"]["images_without_lesion"] == 3
    assert out["lesions"]["segmentation"]["auroc"]["mean"] > 0.9
    assert out["criterion_met"]


def test_criterion_not_met_when_segmentation_is_no_better():
    rng = np.random.default_rng(1)
    masks, cells = _masks(rng, 15)
    occlusion = np.stack([np.kron(c, np.ones((MAP_SIZE // GRID,) * 2)) for c in cells]).astype(np.float32)
    blind = rng.normal(0, 0.1, (15, SIZE, SIZE)).astype(np.float32)
    out = compare(blind, occlusion, masks)
    assert out["lesions"]["segmentation_minus_occlusion"]["mean"] < 0
    assert not out["criterion_met"]


def test_tjdr_labels_follow_the_paper():
    from scripts.cartes_explain_tjdr import label_masks

    out = label_masks(np.array([[0, 1, 2], [3, 4, 0]], np.uint8))
    assert out["EX"][0, 1] and out["HE"][0, 2] and out["MA"][1, 0] and out["SE"][1, 1]
    assert sum(m.sum() for m in out.values()) == 4
