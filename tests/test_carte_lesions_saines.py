"""Seconde carte sur images saines : score « 5 % en cyan » et cases de rétine."""

import numpy as np
import pytest
import torch

from scripts.carte_lesions_saines import image_scores, retina_cells


def test_score_uses_retina_cells_only():
    p = np.zeros((4, 4))
    p[0, 0] = 0.9  # hors rétine : ignoré
    p[1, 1] = 0.6
    inside = np.zeros((4, 4), bool)
    inside[1:3, 1:3] = True
    s = image_scores(p, inside)
    assert s["max"] == pytest.approx(0.6)
    assert s["top5_mean"] == pytest.approx(0.6)  # 5 % de 4 cases -> 1 case
    assert s["share_ge_floor"] == pytest.approx(0.25)


def test_score_rejects_empty_retina():
    with pytest.raises(ValueError):
        image_scores(np.zeros((2, 2)), np.zeros((2, 2), bool))


def test_retina_cells_half_rule():
    image = torch.zeros(3, 8, 8)
    image[:, :4, :] = 0.5  # moitié haute dans la rétine
    image[:, 4:6, :4] = 0.5  # case en bas à gauche : à moitié dans la rétine
    cells = retina_cells(image, 2)
    assert cells.tolist() == [[True, True], [True, False]]
