"""Interface de démonstration locale : déposer une image, lire le résultat dans le navigateur.

    python demo.py            # depuis la racine du dépôt, puis ouvrir http://127.0.0.1:8765
    vh-demo --root <dépôt>    # après installation (pip install -e . ou wheel)

Sert les entrées du registre qui ont une option dans `predict.py` (`--dr-screening`,
`--skin` : voir `src/pipeline/registry.py`), sauf les têtes locales (`--glaucoma`),
avec le même `Predictor`, le même contrôle qualité, le même routeur de modalité et les
mêmes avertissements. Écoute seulement sur la
machine locale ; l'image déposée est écrite dans un fichier temporaire, analysée puis
supprimée ; rien n'est conservé ni envoyé ailleurs.

Têtes, seuils et poids ne sont pas dans le paquet : ils sont lus sous `--root` (par défaut
le dossier courant, comme `predict.py`), avec les chemins du registre. Le démarrage échoue
avec la liste des fichiers manquants s'ils n'y sont pas. La page elle-même est livrée avec
le paquet (`src/pipeline/demo_page.html`).

Outil de démonstration, non validé cliniquement : les décisions ne sont pas un diagnostic.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import src.pipeline.registry as registry  # noqa: E402
from src.pipeline.registry import DERMOSCOPY_REQUIRED, REGISTRY  # noqa: E402

# Une tête « local » (glaucome) n'est pas dans le dépôt : l'exiger empêcherait la démo de démarrer.
USAGES = {name: entry for name, entry in REGISTRY.items() if entry.flag and entry.status != "local"}
MAX_BYTES = 20 * 1024 * 1024
HOST = "127.0.0.1"
PAGE_FILE = Path(registry.__file__).with_name("demo_page.html")  # livrée avec le paquet
ROUTER_HEAD = Path("heads/modality_router_v2.pt")
ROUTER_CHECKPOINT = Path("third_party/dinov2/dinov2_vitb14_timm.pth")


def missing_artifacts(root: Path) -> list[str]:
    """Fichiers du registre (têtes, seuils, poids) absents sous `root`. Le routeur est
    facultatif : sans lui, la démo avertit que le type d'image n'est pas vérifié."""
    needed = [p for entry in USAGES.values() for p in (entry.head, entry.thresholds, entry.checkpoint)]
    return sorted({str(p) for p in needed if not (root / p).exists()})


class Analyzer:
    """Charge chaque tête à la première demande (plusieurs Go de poids) et la garde."""

    def __init__(self, device: str, modality_check: bool = True, root: Path = ROOT):
        self.device, self.modality_check, self.root = device, modality_check, Path(root)
        self._predictors, self._router, self._lock = {}, None, Lock()

    def _predictor(self, usage: str):
        from src.pipeline.inference import Predictor

        if usage not in self._predictors:
            entry = USAGES[usage]
            self._predictors[usage] = Predictor(
                self.root / entry.head,
                self.root / entry.checkpoint,
                self.root / entry.thresholds,
                policy=entry.policy,
                device=self.device,
            )
        return self._predictors[usage]

    def _check(self):
        if not self.modality_check:
            return None, "Type d'image non vérifié (routeur désactivé)."
        if self._router is None:
            from src.pipeline.modality_check import ModalityCheck

            head, checkpoint = self.root / ROUTER_HEAD, self.root / ROUTER_CHECKPOINT
            if not (head.exists() and checkpoint.exists()):
                return None, f"Type d'image non vérifié : poids du routeur absents ({checkpoint.name})."
            self._router = ModalityCheck(head, checkpoint)
        return self._router, None

    def __call__(self, usage: str, image_path: Path) -> dict:
        from predict import POLICY_NOTES
        from src.models.embedding_cache import file_fingerprint
        from src.pipeline.inference import DISCLAIMER

        entry = USAGES[usage]
        with self._lock:  # un calcul à la fois : CPU et mémoire du poste
            predictor = self._predictor(usage)
            check, missing = self._check()
            prediction = predictor.predict(image_path)
            prediction.image_sha256 = file_fingerprint(image_path)
            if missing:
                prediction.warnings.append(missing)
            if entry.warning:
                prediction.warnings.append(entry.warning)
            if check is not None:
                seen = check(image_path, declared=predictor.modality)
                prediction.modality = seen.to_dict()
                if seen.warning:
                    prediction.warnings.append(seen.warning)
        out = prediction.to_dict()
        out.update(usage=usage, summary=entry.summary, disclaimer=DISCLAIMER)
        out["policy_note"] = POLICY_NOTES.get(entry.policy)
        return out


def read_image(data: bytes) -> str:
    """Vérifie que les octets sont une image lisible ; renvoie l'extension à utiliser."""
    if not data:
        raise ValueError("aucune image reçue")
    if len(data) > MAX_BYTES:
        raise ValueError(f"image trop lourde (plus de {MAX_BYTES // (1024 * 1024)} Mo)")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
            kind = (image.format or "").lower()
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("fichier illisible comme image") from error
    return {"jpeg": ".jpg", "png": ".png", "tiff": ".tif", "bmp": ".bmp"}.get(kind, ".img")


def make_handler(analyze):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj: dict) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(), "application/json")

        def do_GET(self):  # noqa: N802 (nom imposé par http.server)
            if urlparse(self.path).path != "/":
                return self._send(404, b"", "text/plain")
            self._send(200, page().encode(), "text/html; charset=utf-8")

        def do_POST(self):  # noqa: N802
            url = urlparse(self.path)
            usage = parse_qs(url.query).get("usage", [""])[0]
            if url.path != "/analyse" or usage not in USAGES:
                return self._json(400, {"error": "usage inconnu"})
            if usage == "skin" and parse_qs(url.query).get("dermoscopie") != ["1"]:
                message = DERMOSCOPY_REQUIRED.replace("relancez avec --dermoscopie", "cochez la case « dermatoscope »")
                return self._json(400, {"error": message})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BYTES:
                return self._json(413, {"error": "image trop lourde"})
            data = self.rfile.read(length)
            try:
                suffix = read_image(data)
            except ValueError as error:
                return self._json(400, {"error": str(error)})
            fd, name = tempfile.mkstemp(prefix="vh-demo-", suffix=suffix)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                result = analyze(usage, Path(name))
            except Exception as error:  # message lisible dans la page, détail dans le terminal
                self.log_error("analyse impossible : %r", error)
                return self._json(500, {"error": f"analyse impossible : {error}"})
            finally:
                Path(name).unlink(missing_ok=True)
            result["image"] = "image déposée"  # le chemin temporaire n'a pas de sens pour l'utilisateur
            self._json(200, result)

        def log_message(self, fmt, *args):  # pas de chemin d'image dans le terminal
            sys.stderr.write(f"{self.command} {urlparse(self.path).path} {args[1] if len(args) > 1 else ''}\n")

    return Handler


def page() -> str:
    options = "".join(
        f'<label><input type="radio" name="usage" value="{name}"{" checked" if i == 0 else ""}> {entry.summary}</label>'
        for i, (name, entry) in enumerate(USAGES.items())
    )
    return PAGE_FILE.read_text(encoding="utf-8").replace("{{OPTIONS}}", options)


def main(argv: list[str] | None = None) -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Racine des têtes, seuils et poids (dépôt)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-modality-check", dest="modality_check", action="store_false")
    args = parser.parse_args(argv)
    missing = missing_artifacts(args.root)
    if missing:
        parser.error(
            f"fichiers absents sous {args.root.resolve()} : {', '.join(missing)}. Lancer depuis la racine du "
            "dépôt (têtes et seuils suivis par Git, poids dans third_party/) ou indiquer --root."
        )
    analyzer = Analyzer(args.device, args.modality_check, root=args.root)
    server = ThreadingHTTPServer((HOST, args.port), make_handler(analyzer))
    print(f"Démo sur http://{HOST}:{args.port} (Ctrl+C pour arrêter)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
