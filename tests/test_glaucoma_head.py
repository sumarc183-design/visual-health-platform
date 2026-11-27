"""Vérifie le script de la tête glaucome sur des données synthétiques (aucune donnée réelle)."""

import numpy as np
import pandas as pd

from scripts.glaucoma_head import cross_pairs, duplicates, eye_glaucoma, run, split


def test_eye_labels_from_keywords():
    assert eye_glaucoma("glaucoma") == 1
    assert eye_glaucoma("moderate non proliferative retinopathy，glaucoma") == 1
    assert eye_glaucoma("suspected glaucoma") == -1
    assert eye_glaucoma("normal fundus") == 0
    assert eye_glaucoma("suspected glaucoma, glaucoma") == 1


def test_cross_pairs_and_duplicate_report():
    rng = np.random.default_rng(0)
    X_a = rng.normal(size=(6, 16)).astype(np.float32)
    X_b = rng.normal(size=(4, 16)).astype(np.float32)
    X_b[2] = X_a[1] * 1.0001  # quasi-doublon entre les deux bases
    X_a[5] = X_a[4]  # doublon exact dans A
    assert cross_pairs(X_a, X_b) == [(1, 2)]
    report = duplicates(X_a, [f"I{i}" for i in range(6)], X_b)
    assert report["airogs_independent_groups"] == 5
    assert report["airogs_odir_pairs"] == 1 and report["odir_images_linked"] == [2]


def test_split_keeps_groups_together():
    groups = [f"g{i // 2}" for i in range(100)]
    train, val = split(groups)
    assert {groups[i] for i in train}.isdisjoint({groups[i] for i in val})
    assert len(val) == 20


def test_run_on_separable_synthetic_data():
    rng = np.random.default_rng(1)

    def make(n, rate):
        y = (rng.random(n) < rate).astype(int)
        X = rng.normal(size=(n, 8)).astype(np.float32)
        X[:, 0] += 3.0 * y
        return X, y

    X_air, y_air = make(600, 0.2)
    X_odir, y_odir = make(200, 0.3)
    label = y_odir.copy()
    label[:10] = -1  # suspects
    odir = pd.DataFrame({"key": [f"{i}_left.jpg" for i in range(200)], "patient": [str(i // 2) for i in range(200)]})
    odir["glaucoma"] = label
    result, head = run(X_air, y_air, [str(i) for i in range(600)], X_odir, odir, excluded={10, 11})
    main = result["odir_main"]
    assert main["n_eyes"] == 200 - 10 - 2
    assert result["odir_suspects_as_glaucoma"]["n_eyes"] == 198
    assert result["airogs"]["train"] == 480 and result["airogs"]["val"]["n"] == 120
    assert main["auroc"] > 0.9 and result["criterion_met"]
