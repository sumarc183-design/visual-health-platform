"""Vérifie le chargeur AIROGS Lite (apprentissage de la tête glaucome)."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.airogs_dataset import AIROGSDataset


@pytest.fixture
def airogs_root(tmp_path):
    (tmp_path / "cfp").mkdir()
    rows = [("DEV00000", "NRG"), ("DEV00001", "RG"), ("DEV00002", "NRG")]
    rng = np.random.default_rng(0)
    for name, _ in rows:
        Image.fromarray((rng.random((48, 64, 3)) * 255).astype(np.uint8)).save(tmp_path / "cfp" / f"{name}.jpg")
    pd.DataFrame(rows, columns=["aimi_id", "class"]).to_csv(tmp_path / "dev_labels.csv", index=False)
    return tmp_path


def test_labels_keys_and_one_group_per_image(airogs_root):
    ds = AIROGSDataset(airogs_root, image_size=32)
    assert len(ds) == 3
    assert ds.df["glaucoma"].tolist() == [0, 1, 0] and ds.df["diagnosis"].tolist() == [0, 1, 0]
    assert ds.groups == ["DEV00000", "DEV00001", "DEV00002"]
    assert ds.image_keys[1] == "airogs/DEV00001"
    image, labels = ds[1]
    assert image.shape == (3, 32, 32) and labels.tolist() == [1.0]


def test_unknown_class_is_refused(airogs_root):
    pd.DataFrame({"aimi_id": ["DEV00000"], "class": ["U"]}).to_csv(airogs_root / "dev_labels.csv", index=False)
    with pytest.raises(ValueError, match="classes inconnues"):
        AIROGSDataset(airogs_root)


def test_missing_image_is_refused(airogs_root):
    (airogs_root / "cfp" / "DEV00002.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="1 images absentes"):
        AIROGSDataset(airogs_root)
