"""Passage unique : réservation exclusive, rapport complet ou absent."""

import json

import pytest

from src.eval.single_run import single_run


def test_report_is_written_once_with_lf(tmp_path):
    result = tmp_path / "test.json"
    with single_run(result) as save:
        save({"a": 1})
    assert json.loads(result.read_text(encoding="utf-8")) == {"a": 1}
    assert b"\r" not in result.read_bytes()
    assert list(tmp_path.iterdir()) == [result]
    with pytest.raises(SystemExit, match="passage unique"), single_run(result):
        pytest.fail("le calcul ne doit pas être relancé")
    assert list(tmp_path.iterdir()) == [result]


def test_second_simultaneous_run_is_refused(tmp_path):
    result = tmp_path / "test.json"
    with single_run(result) as save:
        with pytest.raises(SystemExit, match="en cours"), single_run(result):
            pytest.fail("deux passages simultanés")
        save({})


def test_interrupted_run_is_not_restarted(tmp_path):
    result = tmp_path / "test.json"
    with pytest.raises(ValueError), single_run(result):
        raise ValueError("interruption")
    assert not result.exists()
    with pytest.raises(SystemExit, match="interrompu"), single_run(result):
        pytest.fail("relance silencieuse")


def test_unwritable_report_leaves_no_partial_file(tmp_path):
    result = tmp_path / "test.json"
    with pytest.raises(TypeError), single_run(result) as save:
        save({"a": object()})
    assert not result.exists()


def test_second_save_in_the_same_run_is_refused(tmp_path):
    result = tmp_path / "test.json"
    with pytest.raises(RuntimeError, match="déjà écrit"), single_run(result) as save:
        save({"a": 1})
        save({"a": 2})
    assert json.loads(result.read_text(encoding="utf-8")) == {"a": 1}
