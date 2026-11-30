"""Plan photos cliniques : lecture de DDI, critère, écart entre groupes, garde-fous (données synthétiques)."""

import sys

import numpy as np
import pandas as pd
import pytest

import scripts.photos_cliniques as pc


def write_ddi(tmp_path, rows):
    pd.DataFrame(rows, columns=["DDI_ID", "DDI_file", "skin_tone", "malignant", "disease"]).to_csv(
        tmp_path / "ddi_metadata.csv", index=False
    )


def test_ddi_table_maps_tones_and_labels(tmp_path):
    write_ddi(tmp_path, [(2, "000002.png", 56, "False", "nevus"), (1, "000001.png", 12, "True", "melanoma")])
    t = pc.ddi_table(tmp_path)
    assert list(t["DDI_file"]) == ["000001.png", "000002.png"]
    assert list(t["tone"]) == ["I-II", "V-VI"] and list(t["malignant"]) == [1, 0]


def test_ddi_table_refuses_unknown_values(tmp_path):
    write_ddi(tmp_path, [(1, "000001.png", 99, "True", "x")])
    with pytest.raises(ValueError, match="skin_tone"):
        pc.ddi_table(tmp_path)
    write_ddi(tmp_path, [(1, "000001.png", 12, "maybe", "x")])
    with pytest.raises(ValueError, match="malignant"):
        pc.ddi_table(tmp_path)


def test_ddi_table_accepts_the_stanford_column(tmp_path):
    pd.DataFrame(
        [(1, "000001.png", 34, 1, "melanoma"), (2, "000002.png", 56, 0, "nevus")],
        columns=["DDI_ID", "DDI_file", "skin_tone", "malignancy(malig=1)", "disease"],
    ).to_csv(tmp_path / "ddi_metadata.csv", index=False)
    t = pc.ddi_table(tmp_path)
    assert list(t["malignant"]) == [1, 0] and list(t["tone"]) == ["III-IV", "V-VI"]


def test_criterion_reads_the_lower_bound():
    assert pc.criterion_met({"diff": -0.02, "ci": [-0.04, 0.0]})
    assert not pc.criterion_met({"diff": -0.02, "ci": [-0.06, 0.02]})


def test_group_difference_sign_and_interval():
    rng = np.random.default_rng(0)
    n = 200
    y = rng.integers(0, 2, n)
    a = np.arange(n) < n // 2
    b = ~a
    p = np.where(a, y + rng.normal(0, 0.3, n), rng.normal(0, 1, n))  # bon classement dans a, hasard dans b
    groups = [str(i) for i in range(n)]
    d = pc.group_difference(y, p, groups, a, b)
    assert d["difference"] < -0.3 and d["ci95"][1] < 0 and d["draws"] > 900


def test_in_domain_scores_are_out_of_fold():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 8)).astype(np.float32)
    y = np.zeros((60, len(pc.EVALUATED)), dtype=np.float32)
    y[np.arange(60), np.arange(60) % len(pc.EVALUATED)] = 1
    groups = [str(i // 2) for i in range(60)]
    out = pc.in_domain_scores(X, y, y.argmax(1), groups)
    assert out.shape == y.shape and np.isfinite(out).all() and (out > 0).all()


def test_refuses_without_validation_or_before_the_proposal(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["photos_cliniques.py", "pad", "--root", str(tmp_path)])
    with pytest.raises(SystemExit):
        pc.main()
    monkeypatch.setattr(sys, "argv", ["x", "pad", "--plan-valide", "2026-11-01", "--root", str(tmp_path)])
    with pytest.raises(SystemExit, match="antérieure"):
        pc.main()
