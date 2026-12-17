"""Jichi : choix des photos, lecture des stades et rapport (données synthétiques)."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts import brset, jichi

NAMES = ("1_1_L", "1_2_R", "1_3_L", "1_10_R", "2_2_R", "2_1_R")


@pytest.fixture
def root(tmp_path, monkeypatch):
    folder = tmp_path / jichi.IMAGES
    folder.mkdir(parents=True)
    for name in NAMES:
        (folder / f"{name}.jpg").write_bytes(b"")
    monkeypatch.setattr(jichi, "EXPECTED_IMAGES", len(NAMES))
    monkeypatch.setattr(jichi, "EXPECTED_PATIENTS", 2)
    return tmp_path


def write_labels(root, stages=("ndr", "sdr", "pdr", "pdr", "ppdr", "ndr")):
    frame = pd.DataFrame({"Image": [f"{n}.jpg" for n in NAMES], jichi.MAIN: stages, jichi.FOUR_FIELDS: "pdr"})
    frame.to_csv(root / jichi.IMAGES / "list.csv", index=False)


def test_first_photo_of_each_eye_is_kept_without_reading_the_stages(root):
    table = jichi.image_table(root)  # aucun fichier de stades dans le dossier
    assert list(table["image_id"]) == ["1_2_R.jpg", "1_1_L.jpg", "2_1_R.jpg"]
    assert list(table["eye"]) == ["D", "G", "D"]


def test_incomplete_base_or_unknown_name_is_an_error(root):
    (root / jichi.IMAGES / "2_2_R.jpg").unlink()
    with pytest.raises(ValueError, match="incomplète"):
        jichi.image_table(root)
    (root / jichi.IMAGES / "autre.jpg").write_bytes(b"")
    with pytest.raises(ValueError, match="inattendu"):
        jichi.image_table(root)


def test_stages_are_matched_by_photo_name(root):
    write_labels(root)
    table = jichi.read_grades(root, jichi.image_table(root))
    assert list(table["grade"]) == [1, 0, 0] and set(table["grade_four_fields"]) == {3}
    write_labels(root, ("ndr", "sdr", "?", "pdr", "ppdr", "ndr"))
    with pytest.raises(ValueError, match="inconnu"):
        jichi.read_grades(root, jichi.image_table(root))


def test_report_has_every_measure_of_the_plan(monkeypatch):
    monkeypatch.setattr(brset, "N_BOOT", 60)
    monkeypatch.setattr(brset, "DRAWS", 5)
    rng = np.random.default_rng(0)
    grade = np.repeat(rng.choice(4, 600, p=[0.6, 0.2, 0.1, 0.1]), 2)
    table = pd.DataFrame(
        {
            "group": np.repeat([f"jichi/{i}" for i in range(600)], 2),
            "eye": np.tile(["D", "G"], 600),
            "grade": grade,
            "grade_four_fields": np.minimum(grade + (rng.random(1200) < 0.1), 3),
        }
    )
    p = 1 / (1 + np.exp(1 - 2.5 * (grade >= 1) - rng.normal(0, 1, 1200)))
    report = brset.json_safe({"structure": jichi.structure(table), **jichi.analyse(table, p, 0.12, 0.18)})
    assert "jichi/" not in json.dumps(report, allow_nan=False)
    assert set(report["verdicts"]) == {
        "1_served_screening",
        "2_false_alerts",
        "3_calibration",
        "positive_patients_in_test",
    }
    assert set(report["secondary"]) == {
        "three_levels",
        "refer_from_stage_2",
        "sample_size",
        "served_screening_four_field_stage",
    }
    assert report["structure"]["patients"] == 600
