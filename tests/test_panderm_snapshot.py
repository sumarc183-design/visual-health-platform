"""Constat E (audit du 19 nov.) : les empreintes des entrées PanDerm détectent un changement à effectif égal."""

import numpy as np

from scripts.panderm_snapshot import differences, digest


def test_digest_detects_order_and_label_changes():
    keys, groups = ["a", "b", "c"], ["p1", "p1", "p2"]
    assert digest(keys) == digest(list(keys))
    assert digest(keys) != digest(["b", "a", "c"])  # ordre
    assert digest(groups) != digest(["p1", "p2", "p2"])  # patient changé, même effectif
    y = np.array([[1, 0], [0, 1]], np.float32)
    assert digest(y) != digest(y[::-1].copy())
    assert digest(np.array(["x", float("nan")], object)) == digest(np.array(["x", float("nan")], object))


def test_differences_lists_changed_inputs():
    old = {"bases": {"derm12345": {"groups": "aa", "n": 3}}, "annotations": {"m.csv": "f1"}}
    new = {"bases": {"derm12345": {"groups": "bb", "n": 3}}, "annotations": {"m.csv": "f1"}}
    assert differences(old, old) == []
    assert differences(old, new) == ["bases/derm12345/groups : aa → bb"]


def _write(text):
    return lambda p: p.write_text(text, encoding="utf-8")


def test_publish_atomically_keeps_references_when_a_write_fails(tmp_path):
    """Constat F1 (audit du 20 nov.) : une écriture en échec ne touche aucun fichier existant."""
    import pytest

    from scripts.panderm_snapshot import publish_atomically

    a, b, c = tmp_path / "a.npz", tmp_path / "b.npz", tmp_path / "m.json"
    for f, v in ((a, "A0"), (b, "B0"), (c, "M0")):
        f.write_text(v, encoding="utf-8")

    def boom(p):
        raise RuntimeError("disque plein")

    with pytest.raises(RuntimeError):
        publish_atomically({a: _write("A1"), b: boom, c: _write("M1")})
    assert [f.read_text(encoding="utf-8") for f in (a, b, c)] == ["A0", "B0", "M0"]
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.npz", "b.npz", "m.json"]

    prints = publish_atomically({a: _write("A1"), b: _write("B1"), c: _write("M1")})
    assert [f.read_text(encoding="utf-8") for f in (a, b, c)] == ["A1", "B1", "M1"]
    assert set(prints) == {"a.npz", "b.npz", "m.json"}
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.npz", "b.npz", "m.json"]


def test_publish_atomically_restores_previous_run_when_replace_fails(tmp_path, monkeypatch):
    """Une erreur pendant le remplacement restaure la version précédente complète."""
    import os

    import pytest

    import scripts.panderm_snapshot as snap

    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    a.write_text("A0", encoding="utf-8")
    b.write_text("B0", encoding="utf-8")
    real, calls = os.replace, []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) == 4:  # remplacement de b par son temporaire
            raise OSError("interrompu")
        real(src, dst)

    monkeypatch.setattr(snap.os, "replace", flaky)
    with pytest.raises(OSError):
        snap.publish_atomically({a: _write("A1"), b: _write("B1")})
    monkeypatch.setattr(snap.os, "replace", real)
    assert [a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8")] == ["A0", "B0"]
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.npz", "b.npz"]
