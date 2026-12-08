"""Tête glaucome v2 : chargeur Chákṣu, apprentissage équilibré, choix et règle de remplacement."""

import numpy as np
import pytest
from PIL import Image

from scripts import glaucome_v2 as v2
from src.data.chaksu_dataset import DEVICES, SPLITS, ChaksuDataset

S, N = "GLAUCOMA  SUSUPECT", "NORMAL"  # faute d'orthographe présente dans les fichiers d'origine


@pytest.fixture
def chaksu_root(tmp_path):
    names = {"Bosch": {"Train": "Image101", "Test": "P10_Image2"}, "Forus": {"Train": "1", "Test": "100"}}
    names["Remidio"] = {"Train": "17521", "Test": "IMG_3709"}
    rng = np.random.default_rng(0)
    for split in SPLITS:
        decisions = tmp_path / split / "6.0_Glaucoma_Decision"
        decisions.mkdir(parents=True)
        for device in DEVICES:
            folder = tmp_path / split / "1.0_Original_Fundus_Images" / device
            folder.mkdir(parents=True)
            Image.fromarray((rng.random((48, 64, 3)) * 255).astype(np.uint8)).save(
                folder / f"{names[device][split]}.JPG", format="JPEG"
            )
            listed = names[device].values() if device == "Bosch" else [names[device][split]]
            rows = [
                ",".join([f"{s}.jpg-{s}-1.jpg", *([S, S, S, N, N] if split == "Train" else [S, S, N, N, N])])
                for s in listed
            ]
            text = "Images,Expert.1,Expert.2,Expert.3,Expert.4,Expert.5\n" + "\n".join(rows) + "\n"
            (decisions / f"Glaucoma_Decision_Comparison_{device}_majority.csv").write_text(text, encoding="utf-8")
    return tmp_path


def test_majority_of_experts_gives_the_label(chaksu_root):
    ds = ChaksuDataset(chaksu_root, image_size=32)
    assert len(ds) == 6
    assert ds.df["glaucoma"].tolist() == [1, 1, 1, 0, 0, 0]
    assert "Bosch/P10" in ds.groups
    image, labels = ds[0]
    assert image.shape == (3, 32, 32) and labels.tolist() == [1.0]


def test_unlabelled_image_is_refused(chaksu_root):
    folder = chaksu_root / "Train" / "1.0_Original_Fundus_Images" / "Forus"
    (folder / "1.JPG").rename(folder / "2.JPG")
    with pytest.raises(ValueError, match="sans étiquette"):
        ChaksuDataset(chaksu_root)


def _site(rng, n, prevalence, shift, dim=8):
    y = (rng.random(n) < prevalence).astype(int)
    X = rng.normal(0, 1, (n, dim)).astype(np.float32)
    X[:, 0] += 1.5 * y
    X[:, 1] += shift  # signature de l'appareil
    return X, y, [f"p{i}" for i in range(n)]


@pytest.fixture
def sites():
    rng = np.random.default_rng(0)
    return {
        "airogs": _site(rng, 300, 0.1, 0),
        "odir": _site(rng, 200, 0.1, 1),
        "papila": _site(rng, 150, 0.2, 2),
        "hygd": _site(rng, 150, 0.7, 3),
    }


def test_balanced_training_gives_each_site_and_class_the_same_weight(sites, monkeypatch):
    monkeypatch.setattr(v2, "CELL", 40)
    X, y = v2.training_set(sites, "equilibrees")
    assert len(X) == 4 * 2 * 40 and y.mean() == 0.5
    assert len(v2.training_set(sites, "reunies")[0]) == 800
    assert len(v2.training_set(sites, "airogs")[0]) == 300


def test_the_held_out_site_is_never_used_for_training(sites, monkeypatch):
    seen = []

    def fake_fit(subset, training):
        seen.append(set(subset))
        return None

    monkeypatch.setattr(v2, "fit", fake_fit)
    monkeypatch.setattr(v2, "sigmoid_scores", lambda head, X: np.zeros((len(X), 1)))
    v2.leave_site_out(sites, "reunies")
    everything = set(sites)
    assert seen == [everything - {"papila"}, everything - {"hygd"}, everything - {"odir"}]


def test_the_best_mean_on_the_two_held_out_sites_is_chosen(sites, monkeypatch):
    monkeypatch.setattr(v2, "CELL", 60)
    report, _ = v2.select({"retfound": sites, "green": sites})
    best = max(v["mean_auroc_held_out"] for v in report["variants"])
    chosen = next(v for v in report["variants"] if v["variant"] == report["chosen"])
    assert len(report["variants"]) == 6 and chosen["mean_auroc_held_out"] == best


def test_replacement_needs_the_milestone_and_a_clear_gain():
    rng = np.random.default_rng(1)
    y = (rng.random(800) < 0.2).astype(int)
    groups, devices = [str(i) for i in range(800)], np.array(["Remidio"] * 800)
    weak, strong = y * 0.5 + rng.normal(0, 1, 800), y * 2.0 + rng.normal(0, 1, 800)
    better = v2.evaluate(y, groups, devices, weak, strong, 0.0, 0.0)
    assert better["milestone_0_75_met"] and better["goal_0_80_met"] and better["v2_replaces_v1"]
    same = v2.evaluate(y, groups, devices, strong, strong, 0.0, 0.0)
    assert same["milestone_0_75_met"] and not same["v2_replaces_v1"]
