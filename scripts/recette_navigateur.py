"""Recette facultative hors ligne de la démo, avec Playwright, images et scores fictifs."""

import hashlib
import io
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from http.server import ThreadingHTTPServer

from PIL import Image
from playwright.sync_api import sync_playwright

import demo
from src.pipeline.patient_decision import PatientRule

pause = threading.Event()


def analysis(usage, path, maps):
    if not pause.wait(15):
        raise RuntimeError("timeout")
    return dict(
        image_sha256=hashlib.sha256(path.read_bytes()).hexdigest()[:16],
        summary="Dépistage K1",
        quality=dict(usable=True),
        disclaimer="test",
        modality=dict(agrees=True),
        findings=dict(
            DR=dict(
                decision="positif",
                threshold=0.045,
                probability=0.1,
                referable=dict(
                    decision="seuil non atteint", threshold=0.129, nominal_threshold=0.129, threshold_source="EyePACS"
                ),
            )
        ),
    )


def check_page(b, server, width, theme):
    page = b.new_page(viewport=dict(width=width, height=820), color_scheme=theme)
    page.set_default_timeout(6000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:{server.server_port}/")

    def send(n, eye):
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (n, 10, 20)).save(buf, format="PNG")
        page.locator("#file").set_input_files(dict(name="fixture.png", mimeType="image/png", buffer=buf.getvalue()))
        page.select_option("#eye", eye)
        page.click("#go")

    assert page.is_hidden("#skinbox") and page.is_visible("#eyebox")
    page.check("#zones")
    page.check('[name=usage][value=skin]')
    assert page.is_hidden("#eyebox") and page.is_hidden("#zonesbox")
    assert page.is_visible("#skinbox") and page.locator("#dermoscopie").evaluate("e => e.required")
    page.check("#dermoscopie")
    page.check('[name=usage][value=dr_screening]')
    assert not page.is_checked("#dermoscopie") and not page.is_checked("#zones")
    pause.set()
    send(1, "G")
    page.wait_for_selector("#ptundo")
    send(1, "D")
    page.wait_for_selector("text=Aucun doublon ajouté", state="visible")
    send(2, "D")
    page.wait_for_selector("#photos button:nth-child(2)")
    page.click("#ptgo")
    page.wait_for_selector("#ptout b")
    assert "positif" in page.inner_text("#ptout")
    assert "adressage" not in page.inner_text("#ptout")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.click("#photos button:nth-child(1)")
    assert not page.inner_text("#ptout")
    pause.clear()
    send(3, "G")
    page.click("#ptnew")
    pause.set()
    page.wait_for_selector("#go:enabled")
    assert page.is_hidden("#pt") and not errors, errors
    send(4, "G")
    page.wait_for_selector("#ptundo")
    pause.clear()
    send(5, "D")
    page.check('[name=usage][value=skin]')
    pause.set()
    page.wait_for_selector("#go:enabled")
    assert page.is_hidden("#pt") and not page.inner_text("#out") and not errors
    assert page.locator("#file").input_value() == ""
    colors = page.evaluate(
        """() => Object.fromEntries(
        ['fg','card','muted','pos','neg','accent','warn','warnbg','bg','posbg','negbg'].map(
         x=>[x,getComputedStyle(document.documentElement).getPropertyValue('--'+x)]))"""
    )

    def lum(k):
        from PIL.ImageColor import getrgb

        return sum(
            a * ((v / 255 / 12.92) if v <= 10 else ((v / 255 + 0.055) / 1.055) ** 2.4)
            for a, v in zip([0.2126, 0.7152, 0.0722], getrgb(colors[k]), strict=True)
        )

    def ratio(a, b):
        x, y = sorted([lum(a), lum(b)])
        return round((y + 0.05) / (x + 0.05), 2)

    ratios = {
        a + "/" + z: ratio(a, z)
        for a, z in [
            ("fg", "bg"),
            ("muted", "bg"),
            ("accent", "card"),
            ("warn", "warnbg"),
            ("neg", "negbg"),
            ("pos", "posbg"),
        ]
    }
    print(width, theme, ratios)
    assert min(ratios.values()) >= 4.5
    page.close()


def main():
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), demo.make_handler(analysis, patient=PatientRule(0.064, {}).decide)
    ) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=os.environ.get("VH_BROWSER"), headless=True)
                for width in (320, 360, 640, 1280):
                    for theme in ("light", "dark"):
                        check_page(browser, server, width, theme)
                browser.close()
        finally:
            pause.set()
            server.shutdown()


if __name__ == "__main__":
    main()
