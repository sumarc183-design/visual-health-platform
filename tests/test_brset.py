"""BRSET : lecture des étiquettes, découpage, règles, verdicts et petits effectifs (données synthétiques)."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts import brset


def raw_labels(n_patients=600, seed=0):
    rng = np.random.default_rng(seed)
    n = 2 * n_patients
    return pd.DataFrame(
        {
            "image_id": [f"img{i:05d}" for i in range(n)],
            "patient_id": np.repeat([str(i) for i in range(n_patients)], 2),
            "camera": np.repeat(rng.choice(["Canon CR", "NIKON NF5050"], n_patients), 2),
            "patient_age": np.repeat(rng.choice([40.0, 60.0, 70.0, np.nan], n_patients), 2),
            "patient_sex": np.repeat(rng.integers(1, 3, n_patients), 2),
            "exam_eye": np.tile([1, 2], n_patients),
            "diabetes": "yes",
            "DR_ICDR": np.repeat(rng.choice(5, n_patients, p=[0.6, 0.1, 0.1, 0.1, 0.1]), 2),
            **{c: rng.integers(1, 3, n) for c in ("focus", "illumination", "image_field", "artifacts")},
            **{c: rng.integers(0, 2, n) for c in ("drusens", "amd", "macular_edema")},
        }
    )


def scores(table, seed=1, gap=2.5):
    z = np.random.default_rng(seed).normal(0, 1, len(table)) + gap * (table["grade"].to_numpy() >= 1) - 1
    return 1 / (1 + np.exp(-z))


@pytest.fixture(autouse=True)
def faster(monkeypatch):
    monkeypatch.setattr(brset, "N_BOOT", 60)
    monkeypatch.setattr(brset, "DRAWS", 5)


@pytest.fixture
def table():
    return brset.diabetic_table(raw_labels())[0]


def test_only_diabetic_patients_with_a_grade_and_an_eye_are_kept():
    raw = raw_labels(20).astype({"diabetes": object, "DR_ICDR": float})
    raw.loc[0:1, "diabetes"] = "no"
    raw.loc[2, "diabetes"] = np.nan  # l'autre image du même patient est déclarée : gardée
    raw.loc[4, "DR_ICDR"] = np.nan
    table, excluded = brset.diabetic_table(raw)
    assert len(table) == 37 and "brset/0" not in set(table["group"])
    assert (table["group"] == "brset/1").sum() == 2
    assert excluded == {
        "images_of_other_patients": 2,
        "images_without_grade_or_eye": 1,
        "images_with_unknown_diabetes": 1,
    }
    assert list(table["eye"][:2]) == ["D", "G"]


@pytest.mark.parametrize(
    ("column", "value"),
    [("diabetes", "peut-être"), ("DR_ICDR", 7), ("image_id", "img00001"), ("exam_eye", 3), ("focus", 0), ("amd", 2)],
)
def test_unexpected_values_stop_the_reading(column, value):
    raw = raw_labels(5)
    raw[column] = raw[column].astype(object)
    raw.loc[0, column] = value
    with pytest.raises(ValueError):
        brset.diabetic_table(raw)


def test_column_names_of_both_versions_are_read():
    raw = raw_labels(5).rename(columns={"drusens": "drusen", "illumination": "illuminaton"})
    assert {"drusen", "illumination"} <= set(brset.diabetic_table(raw)[0].columns)
    with pytest.raises(ValueError):
        brset.diabetic_table(raw.drop(columns="amd"))


def test_missing_image_is_an_error_without_its_name(tmp_path, table):
    with pytest.raises(FileNotFoundError) as error:
        brset.add_paths(table, tmp_path)
    assert "img0" not in str(error.value)


def test_both_eyes_stay_on_the_same_side(table):
    groups = table["group"].to_numpy()
    tune, test = brset.split_patients(groups, table["grade"].to_numpy(), brset.SEED)
    assert not set(groups[tune]) & set(groups[test])
    assert (tune | test).all()


def test_local_settings_never_see_the_test_half(table):
    """Changer les scores de « test » ne change ni les seuils, ni le recalage."""
    p = scores(table)
    _, test = brset.split_patients(table["group"].to_numpy(), table["grade"].to_numpy(), brset.SEED)
    first, second = (brset.analyse(table, q, 0.12, 0.18) for q in (p, np.where(test, 1 - p, p)))
    for path in (
        ("2_false_alerts", "thresholds"),
        ("3_calibration", "platt"),
        ("secondary", "three_levels", "thresholds"),
        ("secondary", "refer_from_stage_2", "threshold"),
    ):
        a, b = first, second
        for key in path:
            a, b = a[key], b[key]
        assert a == b, path
    assert first["2_false_alerts"]["rules"] != second["2_false_alerts"]["rules"]


def test_referral_counts_per_100_exams():
    grade = np.repeat([0, 1, 2], [60, 20, 20])
    decided = np.repeat([True, False, True, False, True, False], [15, 45, 10, 10, 18, 2])
    r = brset.referral(grade, decided)
    assert r["per_100_exams"] == {"referred": 43.0, "false_alerts": 15.0, "missed": 12.0, "missed_referable": 2.0}
    assert (r["sensitivity"], r["specificity"], r["referable_sensitivity"]) == (0.7, 0.75, 0.9)


def test_specificity_threshold():
    patients = pd.DataFrame({"grade": [0] * 10 + [1], "score_mean": np.r_[np.arange(10) / 10, 2.0]})
    assert brset.specificity_threshold(patients, 0.9) == 0.9
    assert brset.specificity_threshold(patients, 0.8) == 0.8
    assert brset.specificity_threshold(patients[:10], 1.0) > 0.9


def test_three_levels_cover_every_patient(table):
    patients = brset.patients_of(table, scores(table))
    out = brset.three_levels(patients, patients)
    low, high, shares = out["thresholds"]["low"], out["thresholds"]["high"], out["shares"]
    assert low <= high
    assert shares["healthy_referred_directly"] <= 0.10
    assert shares["sick_without_sign"] <= 0.05
    without_sign = (patients["score_mean"] < low).mean()
    assert without_sign + shares["to_review"] + shares["referred_directly"] == pytest.approx(1)


def results(sens_low=0.85, spec_diff_low=0.05, sens_c_low=0.82, ece=0.03, ece_high=-0.01):
    return (
        {"sensitivity_ci": [sens_low, 0.95]},
        {"ci95": {"specificity_C_minus_A": [spec_diff_low, 0.3], "sensitivity_C": [sens_c_low, 0.95]}},
        {"ece_after": ece, "ece_after_minus_before": {"ci": [-0.1, ece_high]}},
    )


def test_verdicts_follow_the_plan():
    v = brset.verdicts(*results(), 150)
    assert [v[k] for k in ("1_served_screening", "2_false_alerts", "3_calibration")] == [True, True, True]
    assert brset.verdicts(*results(sens_low=0.79), 150)["1_served_screening"] is False
    assert brset.verdicts(*results(spec_diff_low=-0.01), 150)["2_false_alerts"] is False
    assert brset.verdicts(*results(sens_c_low=0.79), 150)["2_false_alerts"] is False  # moins d'alertes, trop de ratés
    assert brset.verdicts(*results(ece=0.06), 150)["3_calibration"] is False
    assert brset.verdicts(*results(ece_high=0.01), 150)["3_calibration"] is False


def test_too_few_positive_patients_gives_no_verdict():
    v = brset.verdicts(*results(), 99)
    assert v["1_served_screening"] is True
    assert v["2_false_alerts"] == v["3_calibration"] == "descriptif"


def test_small_counts_are_hidden(table):
    assert [brset.count(n) for n in (0, 1, 9, 10)] == [0, "<10", "<10", 10]
    assert brset.share(np.ones(9)) is None and brset.share(np.ones(10)) == 1.0
    table.loc[table["group"] == "brset/0", "camera"] = "appareil rare"
    patients = brset.patients_of(table, scores(table))
    cell = brset.subgroups(table, patients, 0.12, 0.18)["camera"]["appareil rare"]
    assert cell["patients"] == "<10" and cell["A"] == cell["C"] == {"sensitivity": None, "specificity": None}


def test_report_is_valid_json_and_names_no_patient(table):
    report = brset.json_safe(brset.analyse(table, scores(table), 0.12, 0.18))
    text = json.dumps(report, allow_nan=False)
    assert "brset/" not in text and "img0" not in text
    assert len(report["secondary"]) == 5


def test_local_rule_reduces_false_alerts_when_the_served_threshold_is_too_low(table):
    out = brset.analyse(table, scores(table, gap=4), 0.05, 0.18)["2_false_alerts"]
    assert out["ci95"]["specificity_C_minus_A"][0] > 0
    assert out["rules"]["C"]["per_100_exams"]["false_alerts"] < out["rules"]["A"]["per_100_exams"]["false_alerts"]


def test_structure_mode_prints_totals_only(tmp_path, monkeypatch, capsys):
    raw_labels(30).to_csv(tmp_path / "labels_brset.csv", index=False)
    monkeypatch.setattr("sys.argv", ["brset.py", "--structure", "--root", str(tmp_path)])
    brset.main()
    printed = capsys.readouterr().out
    assert "patients : 30" in printed and "img0" not in printed


def test_no_subtraction_finds_a_hidden_count():
    """Audit du 18 déc. : 13, « <10 », 0, 0, 0 laissait retrouver 3 avec le total de 16."""
    out = brset.masked({"0": 13, "1": 3, "2": 0, "3": 0, "4": 0})
    assert out == {"0": brset.SECONDARY, "1": "<10", "2": 0, "3": 0, "4": 0}
    out = brset.masked({"0": 40, "1": 25, "2": 3, "3": 0, "4": 12})
    assert out == {"0": 40, "1": 25, "2": "<10", "3": 0, "4": brset.SECONDARY}
    assert brset.masked({"0": 40, "1": 4, "2": 5}) == {"0": 40, "1": "<10", "2": "<10"}
    assert brset.masked({"0": 40, "1": 25}) == {"0": 40, "1": 25}


def test_subgroups_hide_a_second_cell(table):
    table.loc[table["group"] == "brset/0", "camera"] = "appareil rare"
    patients = brset.patients_of(table, scores(table))
    cells = brset.subgroups(table, patients, 0.12, 0.18)["camera"]
    sizes = [cell["patients"] for cell in cells.values()]
    assert sizes.count("<10") == 1 and (sizes.count(brset.SECONDARY) == 1 or len(sizes) == 1)


def test_unknown_annotations_are_not_counted_as_normal():
    """Audit du 18 déc. : 10 patients à mise au point inconnue, tous alertés, comptaient comme « sans défaut »."""
    patients = [f"brset/{i}" for i in range(20)]
    columns = [*brset.QUALITY, *brset.DISEASES]
    table = pd.DataFrame({"group": patients, **{c: pd.array([False] * 20, dtype="boolean") for c in columns}})
    table.loc[:9, "focus"] = pd.NA
    test = pd.DataFrame({"patient": patients, "grade": 0, "score_mean": [0.9] * 10 + [0.1] * 10})
    focus = brset.false_alert_sources(table, test, 0.5)["focus"]
    assert focus["patients_unknown"] == 10 and focus["patients_with"] == 0
    assert focus["alerted_without"] == 0.0 and focus["alerted_unknown"] == 1.0
    assert brset.false_alert_sources(table, test, 0.5)["any_quality_issue"]["patients_unknown"] == 10


def test_a_defect_on_one_photo_wins_over_a_missing_annotation():
    table = pd.DataFrame({"group": ["a", "a", "b", "b"], "focus": pd.array([True, pd.NA, False, pd.NA], "boolean")})
    assert brset.patient_flags(table, ["focus"])["focus"].to_dict() == {"a": 1, "b": -1}


def test_empty_annotation_reads_as_unknown():
    frame = pd.DataFrame({"focus": [1, 2, None]})
    assert brset.flag(frame, ("focus",), "2", "1").tolist() == [False, True, pd.NA]


def test_a_cell_never_lets_negatives_be_deduced(table):
    """Audit du 18 déc. : une seule catégorie de 16 patients dont 13 positifs laissait lire 3 négatifs."""
    patients = brset.patients_of(table, scores(table))
    for cells in brset.subgroups(table, patients, 0.12, 0.18).values():
        for cell in cells.values():
            n, k = cell["patients"], cell["patients_with_retinopathy"]
            if isinstance(n, int) and isinstance(k, int):
                assert n - k == 0 or n - k >= brset.MIN_CELL
                assert k == 0 or k >= brset.MIN_CELL


def test_quantiles_of_small_counts_are_hidden():
    assert [brset.publishable(v) for v in (0.0, 3.5, 9.9, 10.0, 25.0)] == [0.0, "<10", "<10", 10.0, 25.0]
