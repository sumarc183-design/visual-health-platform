"""Interface de démo : page servie, image vérifiée, fichier temporaire supprimé (sans poids)."""

import http.client
import io
import json
import struct
import threading
import urllib.error
import urllib.request
import zlib
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

import demo


@pytest.fixture()
def server():
    seen = []

    def analyze(usage, path, maps):
        seen.append((usage, path, path.exists(), maps))
        return {"findings": {}, "warnings": [], "image": str(path)}

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), demo.make_handler(analyze))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", seen
    httpd.shutdown()
    httpd.server_close()


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (120, 40, 20)).save(buffer, format="PNG")
    return buffer.getvalue()


def post(url, data):
    request = urllib.request.Request(url, data=data, method="POST")
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_page_lists_registered_usages(server):
    url, _ = server
    html = urllib.request.urlopen(url + "/").read().decode("utf-8")
    for name in demo.USAGES:
        assert f'value="{name}"' in html


def test_image_is_analysed_then_deleted(server):
    url, seen = server
    status, body = post(url + "/analyse?usage=skin&dermoscopie=1", png_bytes())
    assert status == 200
    usage, path, existed, maps = seen[0]
    assert maps == ()
    assert usage == "skin" and existed and path.suffix == ".png"
    assert not Path(path).exists()
    assert body["image"] == "image déposée"


def test_rejects_non_image_and_unknown_usage(server):
    url, seen = server
    assert post(url + "/analyse?usage=skin&dermoscopie=1", b"pas une image")[0] == 400
    assert post(url + "/analyse?usage=inconnu", png_bytes())[0] == 400
    assert seen == []


def test_skin_needs_the_dermoscopy_declaration(server):
    url, seen = server
    status, body = post(url + "/analyse?usage=skin", png_bytes())
    assert status == 400 and "dermatoscope" in body["error"]
    assert seen == []
    html = urllib.request.urlopen(url + "/").read().decode("utf-8")
    assert 'id="dermoscopie"' in html


def test_listens_only_locally():
    assert demo.HOST == "127.0.0.1"


def test_page_ships_inside_the_package():
    assert demo.PAGE_FILE.parent.name == "pipeline" and demo.PAGE_FILE.exists()


def test_start_refuses_a_root_without_artifacts(tmp_path, capsys):
    missing = demo.missing_artifacts(tmp_path)
    assert "heads/isic2019_panderm_head.pt" in [m.replace("\\", "/") for m in missing]
    with pytest.raises(SystemExit):
        demo.main(["--root", str(tmp_path)])
    assert "fichiers absents" in capsys.readouterr().err


def test_local_heads_are_not_required_by_the_demo(tmp_path):
    assert "glaucoma" not in demo.USAGES
    assert not [m for m in demo.missing_artifacts(tmp_path) if "glaucoma" in m]


def test_glaucoma_is_offered_only_when_its_files_are_present(tmp_path):
    assert demo.available_usages(tmp_path) == demo.USAGES
    entry = demo.REGISTRY["glaucoma"]
    for file in (entry.head, entry.thresholds, entry.checkpoint):
        assert "glaucoma" not in demo.available_usages(tmp_path)
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).touch()
    usages = demo.available_usages(tmp_path)
    assert "glaucoma" in usages and 'value="glaucoma"' in demo.page(usages)
    assert 'value="glaucoma"' not in demo.page()


def test_only_known_maps_are_requested(server):
    url, seen = server
    assert post(url + "/analyse?usage=dr_screening&carte=zones&carte=autre", png_bytes())[0] == 200
    assert seen[0][3] == ("zones",)
    html = demo.page()
    assert all(f'name="carte" value="{name}"' in html for name in demo.MAPS)


def test_repository_root_has_the_served_heads_and_thresholds():
    root = Path(demo.__file__).resolve().parent
    tracked = [m for m in demo.missing_artifacts(root) if not m.replace("\\", "/").startswith("third_party/")]
    assert tracked == []


def test_page_is_readable_by_assistive_tools():
    html = demo.page()
    assert '<label for="file">' in html and 'aria-live="polite"' in html


def huge_png() -> bytes:
    """PNG minuscule qui annonce 60 000 x 60 000 pixels."""

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 60000, 60000, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b"")


def test_huge_image_gets_a_clean_error(server):
    url, seen = server
    status, body = post(url + "/analyse?usage=dr_screening", huge_png())
    assert status == 400 and "illisible" in body["error"] and seen == []


@pytest.mark.parametrize("length", ["abc", "-1", ""])
def test_invalid_length_gets_a_clean_error(server, length):
    url, seen = server
    connection = http.client.HTTPConnection(url.removeprefix("http://"), timeout=10)
    connection.putrequest("POST", "/analyse?usage=dr_screening")
    connection.putheader("Content-Length", length)
    connection.endheaders()
    assert connection.getresponse().status == 400
    connection.close()
    assert seen == []


@pytest.mark.parametrize(
    "headers", [{"Origin": "http://ailleurs.test"}, {"Origin": "null"}, {"Host": "ailleurs.test:8765"}]
)
def test_requests_from_another_site_are_refused(server, headers):
    url, seen = server
    request = urllib.request.Request(
        url + "/analyse?usage=dr_screening", data=png_bytes(), method="POST", headers=headers
    )
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request)
    assert error.value.code == 403 and seen == []


def test_the_page_itself_is_accepted(server):
    url, seen = server
    request = urllib.request.Request(
        url + "/analyse?usage=dr_screening", data=png_bytes(), method="POST", headers={"Origin": url}
    )
    assert urllib.request.urlopen(request).status == 200 and len(seen) == 1


@pytest.mark.parametrize("agrees", [True, False])
def test_no_map_when_the_router_disagrees(tmp_path, monkeypatch, agrees):
    from types import SimpleNamespace

    from src.pipeline.inference import Prediction

    image = tmp_path / "image.png"
    image.write_bytes(png_bytes())
    prediction = Prediction(image="image.png", quality={}, findings={})
    opinion = SimpleNamespace(to_dict=lambda: {"agrees": agrees}, warning=None if agrees else "Type d'image")
    analyzer = demo.Analyzer("cpu")
    predictor = SimpleNamespace(predict=lambda path: prediction, modality="fundus")
    monkeypatch.setattr(analyzer, "_predictor", lambda usage: predictor)
    monkeypatch.setattr(analyzer, "_check", lambda: (lambda path, declared: opinion, None))
    monkeypatch.setattr(analyzer, "_maps", lambda *args: [{"title": "carte", "png": ""}])
    out = analyzer("dr_screening", image, ("zones",))
    assert bool(out["maps"]) is agrees
    assert any("Cartes non affichées" in w for w in out["warnings"]) is not agrees


@pytest.mark.parametrize("agrees", [True, False])
def test_no_recaled_probability_when_the_router_disagrees(tmp_path, monkeypatch, agrees):
    # audit du 24 déc. (soir) : les images signalées sont exclues de l'apprentissage du recalage
    from types import SimpleNamespace

    from src.pipeline.inference import STATUSES, Prediction

    image = tmp_path / "image.png"
    image.write_bytes(png_bytes())
    finding = {"probability": 0.2, "threshold": 0.3, "decision": "négatif"}
    prediction = Prediction(image="image.png", quality={}, findings={"DR": finding})
    opinion = SimpleNamespace(to_dict=lambda: {"agrees": agrees}, warning=None if agrees else "Type d'image")

    class Site:
        site = "Site test"

        def __call__(self, p):
            return p / 2

    analyzer = demo.Analyzer("cpu", site=Site())
    predictor = SimpleNamespace(predict=lambda path: prediction, modality="fundus")
    monkeypatch.setattr(analyzer, "_predictor", lambda usage: predictor)
    monkeypatch.setattr(analyzer, "_check", lambda: (lambda path, declared: opinion, None))
    out = analyzer("dr_screening", image)
    assert ("site_probability" in out["findings"]["DR"]) is agrees
    assert (out["status"] == STATUSES["modality"]) is not agrees


def test_site_calibration_shows_a_recaled_probability_for_screening_only(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.pipeline.inference import Prediction

    image = tmp_path / "image.png"
    image.write_bytes(png_bytes())
    calls = []

    class Site:
        site = "Site test"

        def __call__(self, p):
            calls.append(p)
            return p / 2

    analyzer = demo.Analyzer("cpu", modality_check=False, site=Site())
    for usage in ("dr_screening", "skin"):
        finding = {"probability": 0.6, "threshold": 0.3, "decision": "positif"}
        prediction = Prediction(image="image.png", quality={}, findings={"DR": dict(finding)})
        predictor = SimpleNamespace(predict=lambda path, p=prediction: p, modality="fundus")
        monkeypatch.setattr(analyzer, "_predictor", lambda usage, p=predictor: p)
        monkeypatch.setattr(analyzer, "_check", lambda: (None, None))
        out = analyzer(usage, image)
        dr = out["findings"]["DR"]
        if usage == "dr_screening":
            assert dr["site_probability"] == 0.3 and dr["decision"] == "positif" and out["site"] == "Site test"
        else:
            assert "site_probability" not in dr and out["site"] is None
    assert calls == [0.6]
    assert "décision inchangée" in demo.page()


@pytest.fixture()
def patient_server():
    calls = []

    def patient(eyes, scores, flagged):
        calls.append((eyes, scores, flagged))
        return {"refer": True, "eyes": {}, "warnings": []}

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), demo.make_handler(lambda *a: {}, patient=patient))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/patient", calls
    httpd.shutdown()
    httpd.server_close()


def post_json(url, obj):
    return post(url, json.dumps(obj).encode())


def test_patient_decision_reads_eyes_scores_and_flags(patient_server):
    url, calls = patient_server
    images = [{"eye": "G", "score": 0.2, "flagged": False}, {"eye": "D", "score": None, "flagged": True}]
    status, body = post_json(url, {"images": images})
    assert status == 200 and body["refer"] is True
    assert calls == [(["G", "D"], [0.2, None], [False, True])]


@pytest.mark.parametrize(
    "images",
    [
        [],
        [{"eye": "X", "score": 0.2}],
        [{"eye": "G", "score": 1.5}],
        [{"eye": "G", "score": True}],
        [{"eye": "G", "score": "0.2"}],
        [{"eye": "G", "score": 0.2, "flagged": "oui"}],
        [{"eye": "G", "score": 0.2}] * (demo.MAX_PATIENT_IMAGES + 1),
        "pas une liste",
    ],
)
def test_patient_decision_refuses_malformed_requests(patient_server, images):
    url, calls = patient_server
    status, body = post_json(url, {"images": images})
    assert status == 400 and "error" in body and calls == []


def test_patient_decision_is_absent_without_the_rule(server):
    url, _ = server
    status, _ = post_json(url + "/patient", {"images": [{"eye": "G", "score": 0.2}]})
    assert status == 404


def announce(url, path, length, headers=()):
    """Statut et message d'une requête POST qui annonce `length` octets sans les envoyer."""
    connection = http.client.HTTPConnection(url.removeprefix("http://").split("/")[0], timeout=10)
    connection.putrequest("POST", path)
    connection.putheader("Content-Length", length)
    for name, value in headers:
        connection.putheader(name, value)
    connection.endheaders()
    response = connection.getresponse()
    status, body = response.status, json.loads(response.read())
    connection.close()
    return status, body["error"]


def test_refusals_keep_their_status_and_message(server, patient_server):
    url, seen = server
    patient_url, calls = patient_server
    analyse = "/analyse?usage=dr_screening"
    too_big = str(demo.MAX_BYTES + 1)
    assert announce(url, analyse, too_big) == (413, "image trop lourde")
    assert announce(url, analyse, "abc") == (400, "taille de l'image absente ou invalide")
    invalid = "taille de la requête absente ou invalide"
    assert announce(patient_url, "/patient", str(demo.MAX_PATIENT_BYTES + 1)) == (400, invalid)
    assert announce(patient_url, "/patient", "-1") == (400, invalid)
    other = (("Origin", "http://ailleurs.test"),)
    assert announce(patient_url, "/patient", "2", other) == (403, "requête d'un autre site refusée")
    assert seen == [] and calls == []


def test_analyzer_applies_rule_b_of_predict():
    from src.pipeline.patient_decision import RESULT, load_patient_rule

    entry = demo.REGISTRY["dr_screening"]
    rule = load_patient_rule(demo.ROOT / entry.head, demo.ROOT / entry.thresholds, result=demo.ROOT / RESULT)
    analyzer = demo.Analyzer("cpu", modality_check=False)
    low, high = rule.threshold / 2, min(1.0, rule.threshold * 2)
    out = analyzer.patient(["G", "D"], [low, high], [False, False])
    assert out == {**rule.decide(["G", "D"], [low, high], [False, False]), "disclaimer": out["disclaimer"]}
    assert out["refer"] is True and out["decisive_eye"] == "D"
    assert analyzer.patient(["G"], [low], [False])["refer"] is False
    assert 'id="eye"' in demo.page() and "/patient" in demo.page()
    # l'œil remis à « non précisé » après chaque image : tests/test_demo_page_js.py
