"""Chargeur HYGD et évaluation sur un second site (données synthétiques)."""

import numpy as np
import pytest
from PIL import Image

from scripts.glaucome_hygd import evaluate
from src.data.hygd_dataset import HYGDDataset


@pytest.fixture
def hygd_root(tmp_path):
    (tmp_path / "Images").mkdir()
    rows = [("0_0.jpg", 0, "GON+"), ("0_1.jpg", 0, "GON+"), ("12_0.jpg", 12, "GON-")]
    # Même mise en page que l'original : virgule finale, donc une colonne vide.
    text = "Image Name,Patient,Label,Quality Score,\n" + "".join(f"{f},{p},{lab},6.1,\n" for f, p, lab in rows)
    (tmp_path / "Labels.csv").write_text(text, encoding="utf-8")
    rng = np.random.default_rng(0)
    for name, _, _ in rows:
        Image.fromarray((rng.random((48, 48, 3)) * 255).astype(np.uint8)).save(tmp_path / "Images" / name)
    return tmp_path


def test_labels_and_patient_groups(hygd_root):
    ds = HYGDDataset(hygd_root, image_size=32)
    assert ds.image_keys == ["hygd/0_0.jpg", "hygd/0_1.jpg", "hygd/12_0.jpg"]
    assert ds.groups == ["0", "0", "12"]
    image, labels = ds[2]
    assert image.shape == (3, 32, 32) and labels.tolist() == [0.0]


def test_missing_image_is_refused(hygd_root):
    (hygd_root / "Images" / "12_0.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="1 images absentes"):
        HYGDDataset(hygd_root)


def test_patient_must_match_the_file_name(hygd_root):
    path = hygd_root / "Labels.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("12_0.jpg,12,", "12_0.jpg,13,"), encoding="utf-8")
    with pytest.raises(ValueError, match="patient"):
        HYGDDataset(hygd_root)


def test_both_criteria_are_reported():
    rng = np.random.default_rng(0)
    groups = np.repeat([f"p{i}" for i in range(280)], 2)
    y = np.repeat((rng.random(280) < 0.65).astype(int), 2)
    p = np.clip(0.02 + 0.06 * y + rng.normal(0, 0.015, len(y)), 0, 1)
    out = evaluate(y, p, groups, frozen_threshold=0.15)
    assert out["frozen"]["criterion_met"] and out["frozen"]["sensitivity"] < 0.1
    assert out["adaptation"]["at_adapted_threshold"]["sensitivity"] > 0.8
