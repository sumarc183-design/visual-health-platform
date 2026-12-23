"""Étape 2 du plan d'adaptation de RETFound-Green (MMRDR), sur données fictives : table, doublons, critères."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

import scripts.green_etape2 as g2


def _mmrdr(tmp_path, rows):
    img = tmp_path / "MMRDR-CFP" / "img"
    img.mkdir(parents=True)
    for name, *_ in rows:
        if name != "absent.jpg":
            (img / name).write_bytes(name.encode())
    frame = pd.DataFrame(rows, columns=["image", "type", "grade", "lr"]).assign(lesion="[0,0,0,0,0,0,0]")
    frame["image"] = "img/" + frame["image"]  # format de FP.csv
    frame.assign(type="FP").to_csv(tmp_path / "MMRDR-CFP" / "FP.csv", index=False)
    return tmp_path


def test_table_any_dr_from_grade_1_and_exclusions(tmp_path):
    root = _mmrdr(
        tmp_path,
        [
            ("tr000001.jpg", "tr", 0, 0),
            ("tr000002.jpg", "tr", 1, 1),
            ("ts000001.jpg", "ts", 4, 0),
            ("ts000002.jpg", "ts", "", 1),
            ("absent.jpg", "ts", 2, 1),
        ],
    )
    table, excluded = g2.read_table(root)
    assert table["key"].tolist() == ["tr000001.jpg", "tr000002.jpg", "ts000001.jpg"]
    assert table["y"].tolist() == [0, 1, 1]
    assert excluded == {"without_valid_grade": 1, "file_missing": 1}
    s = g2.structure(table, excluded)
    assert s["by_grade"] == {"0": 1, "1": 1, "2": 0, "3": 0, "4": 1} and s["any_dr"] == 2
    assert s["by_part"] == {"tr": 2, "ts": 1}


def test_names_without_extension_are_found(tmp_path):
    root = _mmrdr(tmp_path, [("tr000001.jpg", "tr", 2, 0)])
    pd.DataFrame({"type": ["FP"], "image": ["tr000001"], "grade": [2], "lr": [0]}).to_csv(
        root / "MMRDR-CFP" / "FP.csv", index=False
    )
    table, _ = g2.read_table(root)
    assert table["key"].tolist() == ["tr000001.jpg"]


def test_exact_duplicates_only_identical_bytes(tmp_path):
    used = tmp_path / "raw" / "messidor2"
    used.mkdir(parents=True)
    (used / "a.png").write_bytes(b"identique")
    (used / "b.png").write_bytes(b"identiqUE")  # même taille, autres octets
    new = tmp_path / "new"
    new.mkdir()
    (new / "x.jpg").write_bytes(b"identique")
    (new / "y.jpg").write_bytes(b"identiqUe")
    (new / "z.jpg").write_bytes(b"autre taille")
    paths = [str(new / n) for n in ("x.jpg", "y.jpg", "z.jpg")]
    assert g2.exact_duplicates(paths, tmp_path / "raw", ("messidor2",)) == [0]


def _scores(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)
    noise = rng.normal(size=n)
    return y, {"V": y + 1.5 * noise, "K1": y + 0.8 * noise, "G": y + 0.3 * noise}


def test_measure_and_paired_bootstrap(monkeypatch):
    monkeypatch.setattr(g2, "N_BOOT", 50)
    y, p = _scores()
    point = g2.measure(y, p, g_threshold=0.5)
    assert point["auroc_G_minus_V"] == pytest.approx(point["auroc_G"] - point["auroc_V"])
    assert point["specificity_G_minus_V"] > 0
    ci = g2.paired_bootstrap(y, p, g_threshold=0.5)
    assert set(ci) == set(point)
    assert all(lo <= hi for lo, hi in ci.values())
    assert ci == g2.paired_bootstrap(y, p, g_threshold=0.5)  # graine fixe


def test_verdict_follows_the_plan_table():
    point = {"specificity_G_minus_V": 0.12}
    ci = {
        "specificity_G_minus_V": [0.05, 0.2],
        "auroc_G_minus_K1": [0.01, 0.03],
        "sensitivity_G_at_eyepacs_threshold": [0.82, 0.9],
    }
    v = g2.verdict(point, ci)
    assert v["criterion_1_false_alerts"] and v["criterion_2_vs_classical"] and v["use_condition_eyepacs_threshold"]
    assert v["consequence"] == "G peut remplacer V après accord"
    v = g2.verdict({"specificity_G_minus_V": 0.09}, ci)  # gain sous +0,10
    assert not v["criterion_1_false_alerts"] and v["consequence"] == "V reste servi"
    v = g2.verdict(point, {**ci, "auroc_G_minus_K1": [-0.01, 0.03], "sensitivity_G_at_eyepacs_threshold": [0.7, 0.9]})
    assert v["criterion_1_false_alerts"] and not v["criterion_2_vs_classical"]
    assert not v["use_condition_eyepacs_threshold"]


def test_refuses_without_step1_rule_or_with_another_g(tmp_path, monkeypatch):
    step1 = tmp_path / "green_etape1.json"
    monkeypatch.setattr(g2, "STEP1", step1)
    with pytest.raises(SystemExit, match="absent"):
        g2.check_step1("abc")
    step1.write_text(json.dumps({"rule_met": False, "g": {"fingerprint": "abc"}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="non remplie"):
        g2.check_step1("abc")
    step1.write_text(json.dumps({"rule_met": True, "g": {"fingerprint": "abc"}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="pas celui"):
        g2.check_step1("autre")
    g2.check_step1("abc")


def test_single_run(tmp_path, monkeypatch):
    root = _mmrdr(tmp_path, [("tr000001.jpg", "tr", 0, 0)])
    result = tmp_path / "green_etape2_mmrdr.json"
    result.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(g2, "RESULT", result)
    monkeypatch.setattr(sys, "argv", ["green_etape2.py", "--g-dir", str(tmp_path), "--root", str(root)])
    with pytest.raises(SystemExit, match="passage unique"):
        g2.main()
