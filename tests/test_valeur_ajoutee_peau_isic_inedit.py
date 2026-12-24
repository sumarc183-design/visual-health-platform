"""Plan peau sur dermoscopies ISIC jamais lues, sur données fictives : base, seuil, critères, verdict."""

import numpy as np
import pandas as pd
import pytest

import scripts.valeur_ajoutee_peau_isic_inedit as vi
from src.eval.decision import choose_threshold


def _rows():
    return pd.DataFrame(
        [
            # isic_id, collection, type, dx1, dx3, patient, lesion
            ("ISIC_0000001", "294", "dermoscopic", "Malignant", "Melanoma in situ", "IP_0000001", None),
            ("ISIC_0000001", "469", "dermoscopic", "Malignant", "Melanoma in situ", "IP_0000001", None),
            ("ISIC_0000002", "294", "dermoscopic", "Benign", "Nevus", None, None),  # image déjà vue
            ("ISIC_0000003", "482", "dermoscopic", "Benign", "Nevus", "IP_0000009", None),  # patient vu
            ("ISIC_0000004", "482", "dermoscopic", "Benign", "Nevus", None, "IL_0000009"),  # lésion vue
            ("ISIC_0000005", "469", "clinical: overview", "Benign", "Nevus", None, None),
            ("ISIC_0000006", "469", "dermoscopic", "Indeterminate", "Atypical melanocytic neoplasm", None, None),
            ("ISIC_0000007", "469", "dermoscopic", "Benign", None, None, None),
            ("ISIC_0000008", "482", "dermoscopic", "Benign", "Nevus", None, "IL_0000002"),
        ],
        columns=["isic_id", "collection", "image_type", "diagnosis_1", "diagnosis_3", "patient_id", "lesion_id"],
    )


def test_select_merges_collections_and_applies_exclusions_in_order():
    used = {"image": {"ISIC_0000002"}, "patient": {"IP_0000009"}, "lesion": {"IL_0000009"}}
    df, counts = vi.select(_rows(), used)
    assert list(df["isic_id"]) == ["ISIC_0000001", "ISIC_0000008"]
    assert df.loc[0, "collection"] == "294;469"
    assert counts == {
        "union": 8,
        "after_seen_images": 7,
        "after_seen_lesions_patients": 5,
        "after_type_and_diagnosis": 2,
    }


def test_used_identifiers_reads_the_csv_of_used_bases(tmp_path):
    (tmp_path / "isic2019").mkdir()
    (tmp_path / "isic2019" / "m.csv").write_text("ISIC_0000002,IP_0000009,IL_0000009\n")
    found = vi.used_identifiers(tmp_path, ("isic2019",))
    assert found == {"image": {"ISIC_0000002"}, "patient": {"IP_0000009"}, "lesion": {"IL_0000009"}}
    with pytest.raises(FileNotFoundError):
        vi.used_identifiers(tmp_path, ("derm12345",))


def test_clusters_patient_then_lesion_then_image():
    df = pd.DataFrame(
        {"isic_id": ["a", "b", "c"], "patient_id": ["IP_1", np.nan, np.nan], "lesion_id": ["IL_1", "IL_2", np.nan]}
    )
    assert vi.clusters(df) == ["IP_1", "IL_2", "c"]


@pytest.mark.parametrize("seed", range(5))
def test_false_alerts_threshold_matches_choose_threshold(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(300) < 0.15).astype(int)
    p = np.round(y * 0.8 + rng.normal(size=300), 2)  # avec des ex aequo
    t = choose_threshold(y, p, "sensitivity", 0.90)
    decided = p >= t
    sens, fa = vi.false_alerts_at(y, p)
    assert sens == pytest.approx(decided[y == 1].mean())
    assert fa == pytest.approx(100 * decided[y == 0].mean())


def _scores(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    noise = rng.normal(size=n)
    groups = [f"g{i // 2}" for i in range(n)]
    return y, y * 2.5 + noise, y * 1.0 + noise, groups


def test_criteria_and_verdict_when_p_is_better():
    y, p, q, g = _scores()
    c = vi.criteria(y, p, q, g)
    assert c["false_alerts_per_100"]["P_minus_KP1"]["ci"][1] < 0
    assert c["melanoma_auroc"]["P_minus_KP1"]["ci"][0] > 0
    assert vi.verdict(c)["plan_line"] == "1 et 2 démontrés"
    assert vi.verdict(vi.criteria(y, q, p, g))["plan_line"] == "KP1 donne moins de fausses alertes que P"


def test_verdict_is_sequential():
    def c(fa, au):
        return {
            "computable": True,
            "false_alerts_per_100": {"P_minus_KP1": {"ci": fa}},
            "melanoma_auroc": {"P_minus_KP1": {"ci": au}},
        }

    assert vi.verdict(c([-3, 1], [0.01, 0.02]))["criterion_2"] is False  # 2 non lu sans 1
    assert vi.verdict(c([-3, -1], [-0.01, 0.02]))["plan_line"] == "1 seul démontré"
    assert vi.verdict(c([-3, 1], [0.01, 0.02]))["plan_line"] == "1 non démontré : aucune valeur ajoutée démontrée"


def test_report_refuses_a_second_run(tmp_path, monkeypatch):
    report = tmp_path / "r.json"
    report.write_text("{}")
    monkeypatch.setattr(vi, "REPORT", report)
    with pytest.raises(SystemExit):
        vi.report(None)


def test_a_collection_without_melanoma_is_not_computable_and_does_not_stop_the_report():
    y, p, q, g = _scores()
    none = np.zeros_like(y)
    c = vi.criteria(none, p, q, g)
    assert c == {"computable": False, "reason": "une seule classe"}
    assert vi.verdict(c)["plan_line"] == "non calculable"
    one = np.zeros_like(y)
    one[0] = 1  # un seul mélanome : il manque dans une partie des tirages, le calcul tient
    assert vi.criteria(one, p, q, g)["computable"] is True
    assert vi.criteria(y, p, q, g)["computable"] is True


def test_finite_replaces_nan_so_the_report_is_written():
    import json

    out = vi.finite({"a": float("nan"), "b": [np.float64("inf"), 1.0], "c": (2, np.nan)})
    assert out == {"a": None, "b": [None, 1.0], "c": [2, None]}
    json.dumps(out, allow_nan=False)
