"""`predict.py --skin` exige `--dermoscopie` (plan docs/plans/declaration_dermoscopie.md)."""

import sys

import pytest

import predict
from src.pipeline.registry import DERMOSCOPY_REQUIRED


class Reached(Exception):
    """Levée à la place du chargement des poids : les options ont été acceptées."""


def _run(monkeypatch, *options):
    def refuse_loading(*args, **kwargs):
        raise Reached

    monkeypatch.setattr(predict, "Predictor", refuse_loading)
    monkeypatch.setattr(sys, "argv", ["predict.py", "lesion.jpg", *options])
    predict.main()


def test_skin_without_declaration_is_refused_before_any_score(monkeypatch, capsys):
    with pytest.raises(SystemExit) as stop:
        _run(monkeypatch, "--skin")
    assert stop.value.code != 0
    assert "--dermoscopie" in capsys.readouterr().err
    assert "dermatoscope" in DERMOSCOPY_REQUIRED


def test_declaration_alone_is_a_usage_error(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--dr-screening", "--dermoscopie")
    assert "avec --skin seulement" in capsys.readouterr().err


def test_skin_with_declaration_goes_on_to_the_model(monkeypatch):
    with pytest.raises(Reached):
        _run(monkeypatch, "--skin", "--dermoscopie")
