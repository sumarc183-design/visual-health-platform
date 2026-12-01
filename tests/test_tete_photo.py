"""Tête photo : découpage, critère et passage complet sur données synthétiques."""

import numpy as np
import pandas as pd
import torch

from scripts.tete_photo import criterion_met, run, split_by_group
from src.data.isic_dataset import CLASS_NAMES


def test_split_has_no_shared_group_and_expected_sizes():
    groups = [f"p{i // 2}" for i in range(400)]
    fit, val, test = split_by_group(groups)
    g = np.asarray(groups)
    assert not (set(g[fit]) & set(g[val]) or set(g[fit]) & set(g[test]) or set(g[val]) & set(g[test]))
    assert len(fit) + len(val) + len(test) == 400
    assert 0.10 < len(test) / 400 < 0.20 and 0.10 < len(val) / 400 < 0.20


def test_criterion_needs_both_conditions():
    assert criterion_met({"ci": [0.01, 0.2]}, 0.75)
    assert not criterion_met({"ci": [-0.01, 0.2]}, 0.75)
    assert not criterion_met({"ci": [0.01, 0.2]}, 0.69)


class _Served:
    def probabilities(self, X):
        rng = np.random.default_rng(1)
        return torch.from_numpy(rng.random((len(X), len(CLASS_NAMES))).astype(np.float32))


def test_run_end_to_end_and_removes_ddi_linked_to_pad():
    rng = np.random.default_rng(0)
    codes = np.array(["BCC", "SCC", "MEL", "ACK", "NEV", "SEK"])
    diag = codes[rng.integers(0, 6, 360)]
    centers = rng.normal(size=(6, 16))
    X_pad = (centers[np.searchsorted(np.sort(codes), diag)] + rng.normal(scale=2, size=(360, 16))).astype(np.float32)
    meta_pad = pd.DataFrame({"img_id": [f"i{k}" for k in range(360)], "patient_id": [f"p{k // 2}" for k in range(360)]})
    meta_pad["diagnostic"] = diag
    n = 180
    X_ddi = rng.normal(size=(n, 16)).astype(np.float32)
    X_ddi[0] = X_pad[0]  # lié à PAD-UFES-20 : doit être retiré
    meta_ddi = pd.DataFrame(
        {
            "DDI_file": [f"{k:06d}.png" for k in range(n)],
            "malignant": rng.integers(0, 2, n),
            "tone": np.array(["I-II", "III-IV", "V-VI"])[np.arange(n) % 3],
        }
    )
    out, head = run(meta_pad, X_pad, meta_ddi, X_ddi, _Served())
    assert out["ddi"]["removed_linked_to_pad"] == 1
    assert out["ddi"]["photo_head"]["images"] == n - 1
    assert sum(out["pad"]["split"].values()) == 360
    assert 0 <= out["ddi"]["photo_head"]["auroc"] <= 1
    assert isinstance(out["criterion_met"], bool)
