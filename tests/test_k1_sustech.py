"""SUSTech-SYSU (plan K1, ajout daté), sur données fictives : table ICDR, exclusions, passage unique."""

import sys

import pandas as pd
import pytest

import scripts.k1_sustech as ks


def _base(tmp_path, rows):
    img = tmp_path / "originalImages"
    img.mkdir()
    for name, _ in rows:
        if name != "absent.jpg":
            (img / name).write_bytes(name.encode())
    pd.DataFrame(
        {
            "Fundus_images": [r[0] for r in rows],
            "left_versus_right_eye(left_0_right_1)": 0,
            ks.ICDR: [r[1] for r in rows],
            "DR_grade(American_Academy_of_Ophthalmology)": 0,
            "DR_grade(Scottish_DR_grading_protocol)": 0,
        }
    ).to_csv(img / "drLabels.csv", index=False)
    return tmp_path


def test_icdr_any_dr_includes_laser_scars(tmp_path):
    root = _base(tmp_path, [("0001.jpg", 0), ("0002.jpg", 1), ("0003.jpg", 5), ("0004.jpg", ""), ("absent.jpg", 2)])
    table, excluded = ks.read_table(root)
    assert table["key"].tolist() == ["0001.jpg", "0002.jpg", "0003.jpg"]
    assert table["y"].tolist() == [0, 1, 1]
    assert excluded == {"without_valid_grade": 1, "file_missing": 1}
    s = ks.structure(table, excluded)
    assert s["any_dr"] == 2 and s["by_grade"]["5"] == 1


def test_refuses_unknown_columns(tmp_path):
    (tmp_path / "originalImages").mkdir()
    pd.DataFrame({"image": ["a.jpg"], "grade": [1]}).to_csv(tmp_path / "originalImages" / "drLabels.csv", index=False)
    with pytest.raises(ValueError, match="colonnes"):
        ks.read_table(tmp_path)


def test_single_run(tmp_path, monkeypatch):
    root = _base(tmp_path, [("0001.jpg", 0)])
    result = tmp_path / "k1_sustech.json"
    result.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(ks, "RESULT", result)
    monkeypatch.setattr(sys, "argv", ["k1_sustech.py", "--root", str(root)])
    with pytest.raises(SystemExit, match="passage unique"):
        ks.main()
