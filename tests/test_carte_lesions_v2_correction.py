import numpy as np

from scripts.carte_lesions_v2_correction import display_shares


def test_display_shares_needs_both_coloured_cells_and_a_positive_head():
    coloured = np.array([True, True, False, True])
    head = np.array([True, False, True, True])
    grade = np.array([0, 0, 1, 3])
    out = display_shares(coloured, head, grade)
    assert out["grade0"] == {
        "images": 2,
        "head_positive_share": 0.5,
        "share_with_coloured_cells_floor_only": 1.0,
        "share_with_coloured_cells_floor_and_head": 0.5,
    }
    assert out["grade1"]["share_with_coloured_cells_floor_and_head"] == 0.0
    assert out["grade_ge2"]["share_with_coloured_cells_floor_and_head"] == 1.0
