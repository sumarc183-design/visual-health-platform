"""Modèle classique : apprentissage complet du réseau et coupe d'EyePACS (données synthétiques)."""

import numpy as np
import pytest
import torch

from scripts.finetune_retfound import predict
from scripts.modele_classique import Classic, eyepacs_split, train


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 16).astype(np.float32)
    images = torch.from_numpy(rng.integers(60, 90, (32, 3, 64, 64), dtype=np.uint8))
    images[y == 1, 0] += 120  # malades nettement plus rouges
    return images, y


def fitted(data, seed=0):
    torch.manual_seed(0)
    model = Classic("convnext_atto")
    return train(model, *data, lr=1e-3, epochs=6, seed=seed, device="cpu", batch_size=8)


def test_training_changes_every_layer_and_learns(data):
    torch.manual_seed(0)
    before = Classic("convnext_atto").state_dict()
    model = fitted(data)
    changed = [k for k, v in model.state_dict().items() if v.dtype.is_floating_point and not torch.equal(v, before[k])]
    assert any(k.startswith("net.stem") for k in changed) and not {"mean", "std"} & set(changed)
    p = predict(model, data[0], "cpu")[:, 0]
    assert p[data[1] == 1].mean() > p[data[1] == 0].mean() + 0.2


def test_training_is_reproducible(data):
    a, b = (predict(fitted(data), data[0], "cpu") for _ in range(2))
    assert np.allclose(a, b, atol=1e-5)


def test_both_eyes_of_a_patient_stay_together():
    groups = [str(i // 2) for i in range(400)]
    y = np.random.default_rng(0).integers(0, 2, 400)
    fit, held = eyepacs_split(y, groups)
    assert len(fit) + len(held) == 400
    assert not {groups[i] for i in fit} & {groups[i] for i in held}
