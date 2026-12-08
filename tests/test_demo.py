"""Interface de démo : page servie, image vérifiée, fichier temporaire supprimé (sans poids)."""

import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

import demo


@pytest.fixture()
def server():
    seen = []

    def analyze(usage, path):
        seen.append((usage, path, path.exists()))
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
    usage, path, existed = seen[0]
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


def test_repository_root_has_the_served_heads_and_thresholds():
    root = Path(demo.__file__).resolve().parent
    tracked = [m for m in demo.missing_artifacts(root) if not m.replace("\\", "/").startswith("third_party/")]
    assert tracked == []
