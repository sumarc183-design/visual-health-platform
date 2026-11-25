"""Référence « profil seul » en peau, sur données synthétiques."""

import numpy as np
import pandas as pd

from scripts.baseline_skin_profile import profile_features, profile_scores
from src.data.isic_dataset import CLASS_NAMES


def _frame(n, seed):
    rng = np.random.default_rng(seed)
    age = rng.choice([30.0, 50.0, 70.0, np.nan], n)
    df = pd.DataFrame(
        {
            "age_approx": age,
            "sex": rng.choice(["male", "female", None], n),
            "anatom_site_general": rng.choice(["head/neck", "lower extremity", None], n),
        }
    )
    labels = np.zeros((n, len(CLASS_NAMES)))
    # classe liée à l'âge : NV chez les jeunes, BKL chez les âgés, MEL sinon
    cls = np.where(age == 30.0, 1, np.where(age == 70.0, 4, 0))
    labels[np.arange(n), cls] = 1
    return pd.concat([df, pd.DataFrame(labels, columns=CLASS_NAMES)], axis=1)


def test_features_use_training_categories_and_flag_missing():
    train, test = _frame(200, 0), _frame(50, 1)
    test.loc[0, "anatom_site_general"] = "palms/soles"  # catégorie absente de l'entraînement
    a, b, columns = profile_features(train, test)
    assert a.shape[1] == b.shape[1] == len(columns)
    assert "age_missing" in columns and "sex_missing" in columns
    assert "anatom_site_general_palms/soles" not in columns
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert abs(a[:, columns.index("age")].mean()) < 0.2  # âge centré sur l'entraînement


def test_profile_scores_are_probabilities_and_learn_age():
    train, test = _frame(600, 0), _frame(200, 1)
    proba, info = profile_scores(train, test)
    assert proba.shape == (200, len(CLASS_NAMES))
    assert np.allclose(proba.sum(axis=1), 1.0)
    young = test["age_approx"].to_numpy() == 30.0
    assert proba[young, 1].mean() > 0.8  # NV prédit chez les jeunes
    assert info["converged"]
