"""Empreintes des entrées d'un passage (audit du 1er décembre 2026)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.eval.provenance import check_inputs_unchanged, data_fingerprint, input_fingerprints


def test_fingerprint_changes_with_content(tmp_path: Path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    before = data_fingerprint(f)
    f.write_bytes(b"abd")
    assert data_fingerprint(f) != before
    x = np.zeros((2, 3), dtype=np.float32)
    assert data_fingerprint(x) != data_fingerprint(x.reshape(3, 2))
    assert data_fingerprint(x) != data_fingerprint(x.astype(np.float64))
    df = pd.DataFrame({"key": ["a", "b"], "y": [0, 1]})
    assert data_fingerprint(df) == data_fingerprint(df.copy())
    assert data_fingerprint(df) != data_fingerprint(df.assign(y=[1, 0]))
    with pytest.raises(TypeError):
        data_fingerprint("texte")


def test_check_inputs_unchanged():
    current = input_fingerprints({"x": np.ones(3), "t": pd.DataFrame({"a": [1]})})
    check_inputs_unchanged(dict(current), current)
    with pytest.raises(ValueError, match="absentes"):
        check_inputs_unchanged(None, current)
    with pytest.raises(ValueError, match="x"):
        check_inputs_unchanged({**current, "x": "0" * 16}, current)
    with pytest.raises(ValueError, match="nouvelle"):
        check_inputs_unchanged({"x": current["x"]}, current | {"nouvelle": "1"})
