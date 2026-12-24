"""Base du Paraguay (plan K1), sur données fictives : catégories, contrôle des dossiers, passage unique."""

import sys

import pandas as pd
import pytest

import scripts.k1_paraguay as kp


def _base(tmp_path, rows, folders=None):
    for i, (image, status) in enumerate(rows):
        folder = (folders or {}).get(image, status)
        d = tmp_path / "images" / f"{i + 1}. {folder}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{image}.jpg").write_bytes(str(image).encode())
    pd.DataFrame({"Image": [r[0] for r in rows], "Format": "jpg", "Status": [r[1] for r in rows]}).to_excel(
        tmp_path / kp.ANNOTATIONS, index=False
    )
    return tmp_path


def test_categories_map_to_five_stages(tmp_path):
    rows = [(1, "No DR signs"), (2, "Mild (or early) NPDR"), (3, "Very Severe NPDR"), (4, "Advanced PDR")]
    table = kp.read_table(_base(tmp_path, rows))
    assert table["grade"].tolist() == [0, 1, 3, 4]
    s = kp.structure(table)
    assert s["any_dr"] == 3 and s["referable"] == 2 and s["by_grade"]["3"] == 1


def test_refuses_a_category_that_differs_from_its_folder(tmp_path):
    root = _base(tmp_path, [(1, "No DR signs"), (2, "PDR")], folders={2: "Moderate NPDR"})
    with pytest.raises(ValueError, match="dossier"):
        kp.read_table(root)


def test_refuses_unknown_category(tmp_path):
    with pytest.raises(ValueError, match="inconnues"):
        kp.read_table(_base(tmp_path, [(1, "Ungradable")]))


def test_single_run(tmp_path, monkeypatch):
    root = _base(tmp_path, [(1, "No DR signs")])
    result = tmp_path / "k1_paraguay.json"
    result.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(kp, "RESULT", result)
    monkeypatch.setattr(sys, "argv", ["k1_paraguay.py", "--root", str(root)])
    with pytest.raises(SystemExit, match="passage unique"):
        kp.main()
