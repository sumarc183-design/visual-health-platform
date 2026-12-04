"""Occlusion externe : AUROC des cartes contre la référence de position, sur cartes synthétiques."""

import numpy as np

from scripts.localization_analysis import SIZE
from scripts.occlusion_externe import MAP_SIZE, binary_masks, report_for


def _case(rng, n):
    """Lésions à des positions aléatoires ; une carte qui les suit, une carte qui ne les voit pas."""
    masks, follow, blind = [], [], []
    step = SIZE // MAP_SIZE
    for i in range(n):
        cells = np.zeros((MAP_SIZE, MAP_SIZE), bool)
        if i % 5:  # une image sur cinq sans lésion
            y, x = rng.integers(14, 42, 2)
            cells[y : y + 4, x : x + 4] = True
        full = np.kron(cells, np.ones((step, step))) > 0
        masks.append({"MA": full, "HE": np.zeros_like(full), "EX": np.zeros_like(full), "SE": np.zeros_like(full)})
        follow.append(cells.astype(np.float32) + rng.normal(0, 0.1, cells.shape).astype(np.float32))
        blind.append(rng.normal(0, 0.1, cells.shape).astype(np.float32))
    return masks, np.stack(follow), np.stack(blind)


def test_maps_that_follow_lesions_meet_the_criterion_and_blind_maps_do_not():
    masks, follow, blind = _case(np.random.default_rng(0), 30)
    out = report_for({"RETFound-Green": follow, "RETFound": blind}, masks)
    green = out["RETFound-Green"]["lesions"]
    assert green["images_without_lesion"] == 6 and green["auroc"]["images"] == 24
    assert green["auroc"]["mean"] > 0.9 and out["criterion_met"]
    assert out["green_minus_retfound"]["lesions"]["ci"][0] > 0
    assert out["RETFound-Green"]["HE"]["auroc"]["images"] == 0

    swapped = report_for({"RETFound-Green": blind, "RETFound": follow}, masks)
    assert not swapped["criterion_met"]


def test_coverage_masks_are_binarized_like_idrid():
    """Masques DDR en fraction de couverture (0 à 1) : lésion dès que la couverture est > 0."""
    masks, follow, blind = _case(np.random.default_rng(1), 10)
    partial = [{k: v.astype(np.float32) * 0.3 for k, v in m.items()} for m in masks]
    binary = binary_masks(partial)
    assert all(b[k].dtype == bool and (b[k] == m[k]).all() for b, m in zip(binary, masks, strict=True) for k in m)
    out = report_for({"RETFound-Green": follow, "RETFound": blind}, binary)
    assert out["RETFound-Green"]["MA"]["auroc"]["images"] == 8
