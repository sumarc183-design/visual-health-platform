"""Validation qualité sur DDR : empreinte des poids et taux au seuil."""

import numpy as np
import torch

from scripts.quality_ddr_embeddings import tensor_digest
from scripts.quality_ddr_validation import flags_report


def test_tensor_digest_ignores_serialization_but_not_values(tmp_path):
    state = {"b": torch.ones(2, 3), "a": torch.arange(4.0)}
    torch.save(state, tmp_path / "x.pth")
    torch.save({"state_dict": dict(reversed(list(state.items())))}, tmp_path / "y.pth")
    assert tensor_digest(tmp_path / "x.pth") == tensor_digest(tmp_path / "y.pth")
    state["a"][0] = 1e-3
    torch.save(state, tmp_path / "z.pth")
    assert tensor_digest(tmp_path / "z.pth") != tensor_digest(tmp_path / "x.pth")


def test_flags_report_counts_detections_and_false_alerts():
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.99, 0.10, 0.995, 0.2, 0.1, 0.0])
    r = flags_report(y, p, 0.989, [str(i) for i in range(6)])
    assert r["ungradable_flagged"] == 0.5 and r["false_alert_rate"] == 0.25
    low, high = r["false_alert_rate_ci"]
    assert 0.0 <= low <= 0.25 <= high <= 1.0


def test_confusion_rates():
    from scripts.quality_ddr_second_reading import confusion

    y = np.array([1, 1, 0, 0, 0, 0])
    flags = np.array([True, False, True, False, False, False])
    c = confusion(y, flags)
    assert c["sensitivity"] == 0.5 and c["specificity"] == 0.75
    assert c["ppv"] == 0.5 and c["npv"] == 0.75
    assert c["f1"] == 0.5 and c["flagged_share"] == 2 / 6
    assert np.isnan(confusion(np.zeros(3, int), np.zeros(3, bool))["ppv"])


def test_calibration_bins_cover_all_images():
    from scripts.quality_ddr_second_reading import calibration

    rng = np.random.default_rng(0)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    bins = calibration(y, p)
    assert sum(b["images"] for b in bins) == 1000
    assert bins[0]["observed_ungradable"] < bins[-1]["observed_ungradable"]


def test_review_sample_is_fixed_and_respects_categories():
    import pandas as pd

    from scripts.quality_ddr_review_sample import CATEGORIES, draw

    n = 400
    rng = np.random.default_rng(1)
    level = rng.integers(0, 6, n)
    labels = pd.DataFrame({"key": [f"ddr/x/{i}.jpg" for i in range(n)], "level": level})
    labels["ungradable"] = (level == 5).astype(int)
    scores = rng.random(n)
    scores[: n // 2] = 0.999
    a, b = draw(labels, scores), draw(labels, scores)
    assert a.equals(b) and not a["key"].duplicated().any()
    sel = labels.set_index("key").loc[a["key"]]
    flagged = pd.Series(scores, index=labels["key"]).loc[a["key"]].to_numpy() >= 0.989
    for name, (ungradable, is_flagged, lvl, count) in CATEGORIES.items():
        m = (a["category"] == name).to_numpy()
        assert m.sum() == count
        assert (sel["ungradable"].to_numpy()[m] == ungradable).all() and (flagged[m] == is_flagged).all()
        if lvl is not None:
            assert (sel["level"].to_numpy()[m] == lvl).all()


def test_review_name_is_flat_png():
    from scripts.quality_ddr_kaggle_extras import review_name

    assert review_name("ddr/test/007-1.jpg") == "ddr__test__007-1.png"


def test_undefined_metrics_export_as_strict_json():
    """Constat N4 (audit du 23 nov.) : sans positif, sans alerte ni tirage valide, JSON strict avec null."""
    import json

    from scripts.quality_ddr_second_reading import ci, confusion, with_ci
    from src.eval.provenance import json_safe

    y, flags = np.zeros(4, int), np.zeros(4, bool)
    point = confusion(y, flags)
    report = json_safe({"m": with_ci(point, [confusion(y, flags)] * 3), "empty": ci([])})
    text = json.dumps(report, allow_nan=False)
    back = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert back["m"]["sensitivity"] == {"value": None, "ci": [None, None]}
    assert back["m"]["specificity"]["value"] == 1.0 and back["m"]["flagged_share"]["value"] == 0.0
    assert back["empty"] == [None, None]
