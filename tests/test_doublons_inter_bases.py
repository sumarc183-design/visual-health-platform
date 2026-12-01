import numpy as np

from scripts.doublons_inter_bases import compare, cross_pairs


def _base(X, keys, sha):
    return {"keys": keys, "X": np.asarray(X, dtype=np.float32), "sha": sha}


def test_cross_pairs_only_between_bases():
    test = np.array([[1, 0], [0, 1]], dtype=np.float32)
    ref = np.array([[1, 0.0001], [1, 1], [0, 1]], dtype=np.float32)
    assert sorted(cross_pairs(test, ref, 0.999)) == [(0, 0), (1, 2)]


def test_compare_counts_files_and_near_duplicates():
    test = _base([[1, 0], [0, 1], [1, 1]], ["t1", "t2", "t3"], ["a", "b", "c"])
    ref = _base([[1, 0], [-1, 0]], ["isic/1", "isic/2"], ["z", "b"])
    out = compare(test, ref, 0.999)
    assert out["same_file_isic_keys"] == ["isic/2"]
    assert out["near_duplicate_pairs"] == 1
    assert out["test_images_linked"] == 1
    assert out["near_duplicate_isic_keys"] == ["isic/1"]
