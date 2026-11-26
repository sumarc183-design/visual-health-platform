"""Comparaison rétine « généraliste contre spécialisé », sur données synthétiques."""

import numpy as np
import pandas as pd

import scripts.baseline_generalist_retina as retina


class _Split:
    def __init__(self, split, n, rng):
        self.class_names = ["A", "B"]
        self.df = pd.DataFrame(rng.integers(0, 2, (n, 2)), columns=self.class_names)
        self.image_keys = [f"syn/{split}/{i}" for i in range(n)]
        self.groups = self.image_keys

    def __len__(self):
        return len(self.df)


def test_compare_pairs_models_on_same_images(monkeypatch):
    rng = np.random.default_rng(0)
    splits = {s: _Split(s, 120, rng) for s in ("train", "test")}
    monkeypatch.setattr(retina, "load", lambda name, root, split: splits[split])

    def informative(name, keys):
        split = keys[0].split("/")[1]
        y = splits[split].df.to_numpy(np.float32)
        return np.hstack([y * 2 + rng.normal(0, 0.3, y.shape), rng.normal(0, 1, (len(keys), 6))]).astype(np.float32)

    def noise(name, keys):
        return rng.normal(0, 1, (len(keys), 8)).astype(np.float32)

    report = retina.compare("syn", None, {"good": informative, "bad": noise}, [("good", "bad")])
    assert report["test_images"] == 120 and report["classes_in_test"] == 2
    assert report["auroc_macro"]["good"] > report["auroc_macro"]["bad"] + 0.15
    diff = report["good_minus_bad"]["macro"]
    assert diff["diff"] > 0 and diff["ci"][0] > 0
