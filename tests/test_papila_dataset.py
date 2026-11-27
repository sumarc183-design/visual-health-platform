"""Vérifie le chargeur PAPILA (confirmation secondaire de la tête glaucome)."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.papila_dataset import PAPILADataset


def write_eye(path, rows):
    """Même mise en page que les fichiers PAPILA : deux lignes d'en-tête, une ligne « ID »."""
    header = [
        [None, "Age", "Gender", "Diagnosis", "Refractive_Defect"],
        [None, "Age", "Gender", "Diagnosis", "dioptre_1"],
        ["ID", None, None, None, None],
    ]
    body = [[f"#{pid}", 50, 0, diag, 0.5] for pid, diag in rows]
    pd.DataFrame(header + body).to_excel(path, header=False, index=False)


@pytest.fixture
def papila_root(tmp_path):
    (tmp_path / "ClinicalData").mkdir()
    (tmp_path / "FundusImages").mkdir()
    write_eye(tmp_path / "ClinicalData" / "patient_data_od.xlsx", [("002", 0), ("004", 1)])
    write_eye(tmp_path / "ClinicalData" / "patient_data_os.xlsx", [("002", 2), ("004", 1)])
    rng = np.random.default_rng(0)
    for name in ("RET002OD", "RET002OS", "RET004OD", "RET004OS"):
        Image.fromarray((rng.random((48, 64, 3)) * 255).astype(np.uint8)).save(
            tmp_path / "FundusImages" / f"{name}.jpg"
        )
    return tmp_path


def test_eye_labels_and_patient_groups(papila_root):
    ds = PAPILADataset(papila_root, image_size=32)
    assert ds.image_keys == ["papila/RET002OD.jpg", "papila/RET002OS.jpg", "papila/RET004OD.jpg", "papila/RET004OS.jpg"]
    assert ds.df["label"].tolist() == [0, -1, 1, 1]
    assert ds.df["glaucoma"].tolist() == [0, 0, 1, 1]
    assert ds.groups == ["002", "002", "004", "004"]
    image, labels = ds[2]
    assert image.shape == (3, 32, 32) and labels.tolist() == [1.0]


def test_missing_image_is_refused(papila_root):
    (papila_root / "FundusImages" / "RET004OS.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="1 images absentes"):
        PAPILADataset(papila_root)


def test_unknown_diagnosis_is_refused(papila_root):
    write_eye(papila_root / "ClinicalData" / "patient_data_od.xlsx", [("002", 5), ("004", 1)])
    with pytest.raises(ValueError, match="diagnostic"):
        PAPILADataset(papila_root)
