"""Script de la page de démo exécuté sous Node, réponses différées (audit du 24 déc. 2026, soir).

Une réponse qui arrive après un changement de patient, d'œil ou de liste d'images ne doit
jamais modifier le dossier en cours. Sauté si Node n'est pas installé.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "src" / "pipeline" / "demo_page.html"
HARNESS = Path(__file__).with_name("demo_page_harness.js")
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node absent")


def run(scenario: str) -> dict:
    done = subprocess.run(
        [NODE, str(HARNESS), str(PAGE), scenario], capture_output=True, text=True, encoding="utf-8", timeout=60
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_eye_is_the_one_chosen_when_sending():
    assert run("eye_changed_during_analysis")["eyes"] == ["G"]


def test_the_eye_is_reset_after_each_image():
    # pas deux images « gauche » par oubli
    assert run("eye_is_reset_after_each_image")["eye"] == ""


def test_an_answer_for_the_previous_patient_is_ignored():
    result = run("new_patient_during_analysis")
    assert result["eyes"] == 0
    assert "résultat ignoré" in result["out"]


def test_a_new_patient_clears_the_previous_image():
    result = run("new_patient_resets_the_page")
    assert result["out"] == "" and result["file"] == "" and result["hidden"] is True
    assert result["revoked"] == ["blob:1"]


def test_adding_an_image_clears_the_previous_decision():
    result = run("image_added_after_a_decision")
    assert "Décision par patient" in result["before"]
    assert result["after"] == ""


def test_a_decision_for_an_older_list_is_ignored():
    result = run("image_added_while_deciding")
    assert result["eyes"] == 2
    assert result["ptout"] == ""


def test_the_title_does_not_claim_two_eyes_for_one():
    ptout = run("single_eye_title")["ptout"]
    assert "un seul œil" in ptout and "deux yeux" not in ptout


def test_the_last_image_can_be_removed():
    result = run("remove_last_image")
    assert result["eyes"] == ["G"]
    assert "0 de l'œil droit" in result["list"]


def test_the_previous_preview_is_released():
    assert run("preview_url_is_released")["revoked"] == ["blob:1"]


def test_a_router_disagreement_outranks_a_negative():
    out = run("router_disagrees_with_a_negative")["out"]
    assert "type d'image à vérifier" in out
    assert "badge neg" not in out

    assert 'class="neg"' not in out


def test_duplicate_content_is_not_added():
    result = run("duplicated_content")
    assert result["eyes"] == 1 and "déjà présente" in result["out"]


def test_cancelled_result_is_ignored():
    result = run("cancelled_analysis")
    assert result["eyes"] == 0 and "ignoré" in result["out"]
    job = result["sent"].split("job=")[1].split("&")[0]  # la page demande l'arrêt de cette analyse
    assert len(job) >= 8 and result["stop"] == "/annuler?job=" + job and result["method"] == "POST"
