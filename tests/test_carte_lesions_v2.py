"""Carte v2 : apprentissage avec images saines (cible vide) et score de l'image."""

import numpy as np

from scripts.carte_lesions_v2 import cell_probabilities, fit_weighted, image_score
from scripts.localization_analysis import SIZE

GRID, DIM = 28, 4


def _lesion_images(rng, n):
    tokens = rng.normal(0, 1, (n, GRID * GRID, DIM)).astype(np.float32)
    masks = []
    for i in range(n):
        cells = np.zeros((GRID, GRID), bool)
        cells[10 + i % 5, 12:14] = True
        tokens[i, cells.ravel(), 0] += 3
        full = np.kron(cells, np.ones((SIZE // GRID,) * 2)) > 0
        empty = np.zeros_like(full)
        masks.append({"MA": full, "HE": empty, "EX": empty, "SE": empty})
    return tokens, masks


def test_healthy_images_lower_probabilities_on_lookalike_tokens():
    rng = np.random.default_rng(0)
    tokens, masks = _lesion_images(rng, 10)
    # rétines saines dont une case ressemble à une lésion (dimension 1 seule, pas la 0)
    healthy = rng.normal(0, 1, (10, GRID * GRID, DIM)).astype(np.float32)
    healthy[:, :, 1] += 2
    v1 = fit_weighted(tokens, masks, healthy[:0], "1")
    v2 = fit_weighted(tokens, masks, healthy, "equilibre")
    p1 = cell_probabilities(v1, healthy).mean()
    p2 = cell_probabilities(v2, healthy).mean()
    assert p2 < p1
    lesion_cells = cell_probabilities(v2, tokens)[0, 10, 12:14]
    assert lesion_cells.min() > cell_probabilities(v2, healthy).mean()


def test_image_score_is_max_inside_retina():
    p = np.array([[0.9, 0.1], [0.2, 0.3]])
    inside = np.array([[False, True], [True, True]])
    assert image_score(p, inside) == 0.3


def test_served_map_is_v2_and_published_analyses_keep_v1():
    from src.explainability.lesion_cells import LESION_MODEL, LESION_MODEL_V1, LesionCells

    assert LESION_MODEL != LESION_MODEL_V1
    assert LesionCells(LESION_MODEL_V1).floor is None  # v1 : 5 % en cyan
    assert abs(LesionCells(LESION_MODEL).floor - 0.4725) < 1e-4  # v2 servie : plancher
