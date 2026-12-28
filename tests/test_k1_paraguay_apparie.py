import numpy as np
import pytest

from scripts.k1_paraguay_apparie import compare


def test_paired_tradeoff():
    y = np.array([True, False, True, False] * 3)
    p = np.array([0.3, 0.3, 0.8, 0.01] * 3)
    report = compare(y, p, 0.1, 0.4)
    d = report["local_minus_fixed"]
    assert d["sensitivity"]["value"] == -0.5 and d["false_alerts_per_100"]["value"] == -25
    assert d["missed_per_100"]["value"] == 25
    assert d["sensitivity"]["ci95"][1] <= 0
    with pytest.raises(ValueError):
        compare(y, p * np.nan, 0.1, 0.4)
