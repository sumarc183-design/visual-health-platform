"""Vérifie l'occlusion sur un modèle jouet dont on connaît la zone utile."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.explainability.occlusion import (
    AnalysisCancelled,
    background_test,
    fundus_mask,
    occlusion_map,
    outside_share,
    overlay,
)

SIZE = 64


class RegionModel(nn.Module):
    """Logit de la classe 0 = intensité moyenne d'une région de l'image ;
    classe 1 constante."""

    def __init__(self, region: tuple[slice, slice]):
        super().__init__()
        self.region = region
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logit = x[:, :, self.region[0], self.region[1]].mean(dim=(1, 2, 3)) * self.scale
        return torch.stack([logit, torch.zeros_like(logit)], dim=1)


def fundus_image() -> torch.Tensor:
    """Disque clair (rétine) sur fond noir, comme une image de fond d'œil."""
    yy, xx = np.mgrid[:SIZE, :SIZE]
    disc = (yy - SIZE / 2) ** 2 + (xx - SIZE / 2) ** 2 < (SIZE / 2 - 4) ** 2
    return torch.from_numpy(np.where(disc, 0.9, 0.0)).float().expand(3, SIZE, SIZE).clone()


def test_fundus_mask_separates_retina_from_margins():
    image = fundus_image()
    mask = fundus_mask(image)
    assert mask[SIZE // 2, SIZE // 2] and not mask[0, 0]

    image[:, :, :3] = 1.0  # bande blanche de remplissage
    assert not fundus_mask(image)[SIZE // 2, 0]


def test_occlusion_peaks_on_the_region_the_model_uses():
    center = (slice(24, 40), slice(24, 40))
    heat, base = occlusion_map(RegionModel(center), fundus_image(), class_idx=0, patch=16, stride=8)
    assert heat.shape == (SIZE, SIZE)
    assert base > 0
    assert heat[32, 32] > 0
    assert abs(heat[2, 2]) < 1e-6  # coin jamais lu par le modèle


def test_occlusion_stops_between_batches_when_asked():
    model = RegionModel((slice(24, 40), slice(24, 40)))
    reference, _ = occlusion_map(model, fundus_image(), class_idx=0, patch=16, stride=8, batch_size=4)
    same, _ = occlusion_map(
        model, fundus_image(), class_idx=0, patch=16, stride=8, batch_size=4, should_stop=lambda: False
    )
    assert np.array_equal(reference, same)
    calls = []

    def stop_at_third_batch():
        calls.append(1)
        return len(calls) >= 3

    with pytest.raises(AnalysisCancelled):
        occlusion_map(
            model, fundus_image(), class_idx=0, patch=16, stride=8, batch_size=4, should_stop=stop_at_third_batch
        )
    assert len(calls) == 3  # arrêt au troisième lot, pas à la fin de la carte


def test_background_test_flags_a_model_that_reads_the_margins():
    image = fundus_image()
    reads_center = background_test(RegionModel((slice(24, 40), slice(24, 40))), image, class_idx=0)
    reads_corner = background_test(RegionModel((slice(0, 6), slice(0, 6))), image, class_idx=0)
    assert abs(reads_center["logit_fond_gris"] - reads_center["logit"]) < 1e-6
    assert abs(reads_corner["logit_fond_gris"] - reads_corner["logit"]) > 0.1
    assert 0 < reads_center["part_hors_champ"] < 0.5


def test_outside_share():
    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True
    heat = np.zeros((4, 4))
    heat[0, 0], heat[1, 1] = 3.0, 1.0
    assert outside_share(heat, mask) == 0.75
    assert np.isnan(outside_share(np.zeros((4, 4)), mask))


def test_overlay_highlights_only_the_top_positive_zone():
    image = torch.full((3, 10, 10), 0.5)
    heat = np.zeros((10, 10))
    heat[2, 3], heat[5, 5] = 2.0, -1.0  # négatif : le masquage fait monter le score
    board = overlay(image, heat, fraction=0.01)
    assert board.dtype == np.uint8 and board.shape == (10, 24, 3)
    assert (board[:, :10] == 128).all()  # image d'origine à gauche, intacte
    right = board[:, 14:]
    assert right[2, 3, 1] > right[2, 3, 0]  # zone forte en cyan
    assert (right[5, 5] == right[0, 0]).all()  # partie négative : assombrie comme le reste
    assert (overlay(image, np.zeros((10, 10)))[:, 14:] == right[0, 0]).all()  # carte nulle : rien en cyan


def test_top_pixels_respects_the_budget_on_ties():
    """Constat F6 (audit du 20 nov. 2026) : jamais plus que la part annoncée."""
    from src.explainability.occlusion import top_pixels

    constant = np.ones((20, 20))
    assert top_pixels(constant, 0.05).sum() == 20  # 5 % de 400, pas 100 %
    plateau = np.zeros((20, 20))
    plateau[:10] = 1.0  # 200 pixels ex aequo
    plateau[15, 15] = 2.0
    mask = top_pixels(plateau, 0.05)
    assert mask.sum() == 20 and mask[15, 15]
    assert np.array_equal(mask, top_pixels(plateau.copy(), 0.05))  # départage stable
    few = np.zeros((20, 20))
    few[0, :3] = 1.0  # moins de positifs que le budget : seuls eux
    assert top_pixels(few, 0.05).sum() == 3
    assert not top_pixels(-constant, 0.05).any()  # aucun effet positif : rien
    assert not top_pixels(np.zeros((20, 20)), 0.05).any()


def test_overlay_colours_at_most_the_budget():
    image = torch.full((3, 20, 20), 0.5)
    right = overlay(image, np.ones((20, 20)), fraction=0.05)[:, 24:]
    cyan = right[..., 1] > right[..., 0]
    assert cyan.sum() == 20
