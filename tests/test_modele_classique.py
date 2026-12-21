"""Modèle classique : apprentissage complet du réseau et coupe d'EyePACS (données synthétiques)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.finetune_retfound import predict
from scripts.modele_classique import Classic, build, check_split, eyepacs_split, train

ROOT = Path(__file__).resolve().parents[1]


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


def test_split_does_not_depend_on_how_patient_numbers_are_read():
    numbers = np.repeat(np.random.default_rng(1).choice(50_000, 200, replace=False), 2)
    y = np.random.default_rng(0).integers(0, 2, 400)
    _, from_numbers = eyepacs_split(y, list(numbers))
    _, from_text = eyepacs_split(y, [str(n) for n in numbers])
    assert np.array_equal(from_numbers, from_text)


def test_another_split_than_the_served_one_is_refused():
    with pytest.raises(ValueError, match="1.9.1"):
        check_split(np.arange(10))


def test_k1_outputs_go_to_a_new_folder_ignored_by_git(tmp_path):
    """Audit du 18 déc. : `--out-dir k1` mettait les identifiants EyePACS hors de toute protection."""
    from scripts.modele_classique import check_out_dir

    check_out_dir(ROOT / "embeddings" / "k1_k3_test_neuf")  # ignoré : accepté
    check_out_dir(tmp_path / "hors_depot")  # hors du dépôt : accepté
    with pytest.raises(SystemExit, match="pas ignoré"):
        check_out_dir(ROOT / "docs" / "k1_test")
    (tmp_path / "k1.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="dossier neuf"):
        check_out_dir(tmp_path)


def test_a_git_error_inside_a_repository_is_refused(tmp_path, monkeypatch):
    """Audit V6 : une erreur de Git dans un dépôt ne vaut pas « hors dépôt »."""
    import subprocess

    from scripts.modele_classique import check_out_dir

    (tmp_path / ".git").mkdir()  # faux dépôt : Git y échoue (code 128)
    with pytest.raises(SystemExit, match="pas ignoré"):
        check_out_dir(tmp_path / "sorties")

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    with pytest.raises(SystemExit, match="Git ne répond pas"):
        check_out_dir(ROOT / "embeddings" / "k1_k3_test_neuf")


def test_initial_weights_depend_only_on_the_seed():
    torch.manual_seed(123)
    a = build(7, "convnext_atto").state_dict()
    torch.manual_seed(456)  # état du générateur différent avant la construction
    b = build(7, "convnext_atto").state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize(("n", "batch_size"), [(10, 16), (20, 8)])
def test_every_image_is_seen_once_per_epoch(data, n, batch_size):
    seen: list[int] = []
    model = build(0, "convnext_atto")
    model.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0].shape[0]))
    train(model, data[0][:n], data[1][:n], lr=1e-4, epochs=2, seed=0, device="cpu", batch_size=batch_size)
    assert sum(seen) == 2 * n
