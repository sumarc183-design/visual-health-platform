"""Localisation externe : segmentation par case et AP par groupe, sur données synthétiques."""

import numpy as np

from scripts.localisation_externe import EVAL_GRID, SIZE, fit_cells, group_ap, predict_cells
from src.data.fundus_preprocess import common_mask


def _data(n, rng, grid=14, dim=8):
    """Tokens dont la première dimension annonce la lésion de la case."""
    step = SIZE // grid
    masks, tokens = [], []
    for _ in range(n):
        cells = rng.random((grid, grid)) < 0.1
        masks.append(np.kron(cells, np.ones((step, step))).astype(np.float32))
        t = rng.normal(size=(grid * grid, dim)).astype(np.float32)
        t[:, 0] += 3 * cells.ravel()
        tokens.append(t)
    return np.stack(tokens), masks


def test_cells_learned_on_one_set_transfer_to_another():
    rng = np.random.default_rng(0)
    retina = common_mask(SIZE)
    tok_tr, masks_tr = _data(30, rng)
    tok_te, masks_te = _data(20, rng)
    model = fit_cells(tok_tr, masks_tr, retina)
    pred = predict_cells(model, tok_te)
    assert pred.shape == (20, EVAL_GRID, EVAL_GRID)
    from src.explainability.localization import cell_targets

    y, inside = zip(*[cell_targets(m, EVAL_GRID, retina) for m in masks_te], strict=True)
    y = np.stack(y)[:, inside[0]]
    scores = {"model": pred[:, inside[0]], "position": np.full_like(pred[:, inside[0]], y.mean())}
    out = group_ap(y, scores, [f"g{i // 2}" for i in range(20)], [("model", "position")])
    assert out["model"]["value"] > out["position"]["value"] + 0.3
    assert out["model_minus_position"]["ci"][0] > 0
    assert out["draws"] > 900
