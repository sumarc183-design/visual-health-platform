"""KP1 (plan `docs/plans/valeur_ajoutee_peau.md`) : réseau, boucle et contrôle du découpage."""

import numpy as np
import pytest
import torch

import scripts.modele_classique_peau as kp1


def test_network_has_one_output_per_skin_class():
    assert kp1.ClassicSkin()(torch.rand(2, 3, 64, 64)).shape == (2, len(kp1.CLASS_NAMES))


def test_training_loop_runs_and_reports_each_epoch(monkeypatch):
    monkeypatch.setattr(kp1, "EPOCHS", 2)
    images = torch.randint(0, 256, (5, 3, 64, 64), dtype=torch.uint8)
    y = np.eye(8, dtype=np.float32)[[0, 1, 2, 0, 1]]
    seen = []
    model = kp1.train(kp1.ClassicSkin(), images, y, device="cpu", after_epoch=lambda e, loss: seen.append(e))
    assert seen == [1, 2] and not model.training


def test_macro_auroc_averages_the_classes():
    y = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=np.float32)
    assert kp1.macro_auroc(y, y) == 1.0


def test_split_check_refuses_other_annotations(tmp_path, monkeypatch):
    class Fake:
        keys, targets = ["isic2019/x"], np.zeros((1, 8), np.float32)

    monkeypatch.setattr(kp1, "ImageList", lambda root, split: Fake())
    with pytest.raises(ValueError, match="découpage"):
        kp1.check_split(tmp_path)
