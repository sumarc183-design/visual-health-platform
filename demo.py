"""Interface de démonstration locale : déposer une image, lire le résultat dans le navigateur.

    python demo.py            # depuis la racine du dépôt, puis ouvrir http://127.0.0.1:8765
    vh-demo --root <dépôt>    # après installation (pip install -e . ou wheel)

Sert les entrées du registre qui ont une option dans `predict.py` (`--dr-screening`,
`--skin` : voir `src/pipeline/registry.py`), et les têtes locales (`--glaucoma`) quand leurs
fichiers sont sur le poste, avec le même `Predictor`, le même contrôle qualité, le même routeur de modalité et les
mêmes avertissements. Sur demande, les cartes de `predict.py --explain`, et pour le dépistage
la décision par patient à partir des deux yeux (`predict.py --patient-eyes`, règle B). Écoute seulement sur la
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
import base64
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import src.pipeline.registry as registry  # noqa: E402
from src.pipeline.image_check import read_error  # noqa: E402
from src.pipeline.patient_decision import PatientRuleUnavailable  # noqa: E402
from src.pipeline.registry import DERMOSCOPY_REQUIRED, REGISTRY  # noqa: E402

# Une tête « local » (glaucome) n'est pas dans le dépôt : l'exiger empêcherait la démo de démarrer.
USAGES = {name: entry for name, entry in REGISTRY.items() if entry.flag and entry.status != "local"}
MAX_BYTES = 20 * 1024 * 1024
HOST = "127.0.0.1"
PAGE_FILE = Path(registry.__file__).with_name("demo_page.html")  # livrée avec le paquet
ROUTER_HEAD = Path("heads/modality_router_v2.pt")
ROUTER_CHECKPOINT = Path("third_party/dinov2/dinov2_vitb14_timm.pth")

MAPS = ("zones", "occlusion")  # cartes que la page peut demander
MAX_PATIENT_IMAGES = 20  # décision par patient : images d'un même patient, deux yeux
MAX_PATIENT_BYTES = 64 * 1024
JOB_ID = re.compile(r"[A-Za-z0-9-]{8,64}")  # identifiant d'analyse choisi par la page, pour l'arrêter


def available_usages(root: Path) -> dict:
    """N'offrir que les modèles dont les trois fichiers sont installés."""
    return {
        name: entry
        for name, entry in REGISTRY.items()
        if entry.flag and all((root / p).is_file() for p in (entry.head, entry.thresholds, entry.checkpoint))
    }


def missing_artifacts(root: Path) -> list[str]:
    """Fichiers du registre (têtes, seuils, poids) absents sous `root`. Le routeur est
    facultatif : sans lui, la démo avertit que le type d'image n'est pas vérifié."""
    needed = [p for entry in USAGES.values() for p in (entry.head, entry.thresholds, entry.checkpoint)]
    return sorted({str(p) for p in needed if not (root / p).exists()})


class Analyzer:
    """Charge chaque tête à la première demande (plusieurs Go de poids) et la garde.

    Tous les calculs passent par un seul fil dédié : le serveur ouvre un fil par demande, et
    PyTorch (OpenMP) garde une équipe de fils pour chaque fil appelant, jamais libérée. Sans ce
    fil unique, le nombre de fils croît d'environ 13 à 19 par demande jusqu'au refus du serveur
    (test de charge du 29 décembre 2026 : ~230 analyses, 2 965 fils, `MemoryError`)."""

    def __init__(self, device: str, modality_check: bool = True, root: Path = ROOT, site=None):
        self.device, self.modality_check, self.root = device, modality_check, Path(root)
        self._predictors, self._router, self._lock = {}, None, Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vh-calcul")
        self._patient_rule = None
        self._jobs, self._cancelled, self._jobs_lock = set(), set(), Lock()  # analyses en cours, à arrêter
        self.site = site  # recalage du dépistage sur le site (SiteCalibration), ou None

    def _predictor(self, usage: str):
        from src.pipeline.inference import Predictor

        if usage not in self._predictors:
            entry = REGISTRY[usage]
            self._predictors[usage] = Predictor(
                self.root / entry.head,
                self.root / entry.checkpoint,
                self.root / entry.thresholds,
                policy=entry.policy,
                device=self.device,
            )
        return self._predictors[usage]

    def preload(self, usages) -> dict[str, float]:
        """Charge à l'avance les modèles des usages et le routeur (option --precharger), pour que la
        première analyse d'une présentation ne paie pas le chargement des poids. Renvoie les durées."""
        import time

        def load() -> dict[str, float]:
            durations = {}
            for usage in usages:
                start = time.perf_counter()
                self._predictor(usage)
                durations[usage] = time.perf_counter() - start
            start = time.perf_counter()
            self._check()
            durations["router"] = time.perf_counter() - start
            return durations

        with self._lock:
            return self._run(load)

    def _run(self, function):
        """Exécute `function` dans le fil de calcul unique et renvoie son résultat."""
        return self._worker.submit(function).result()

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

    def cancel(self, job: str) -> bool:
        """Arrête l'analyse `job` (bouton « Ignorer cette analyse ») : en file d'attente, elle n'est pas
        calculée ; en cours, elle s'arrête avant l'étape suivante ou le lot d'occlusion suivant.
        Faux si aucune analyse `job` n'est en cours."""
        with self._jobs_lock:
            if job not in self._jobs:
                return False
            self._cancelled.add(job)
            return True

    def _stopper(self, job: str | None):
        """Fonction sans argument, vraie quand `job` est à arrêter ; None sans identifiant."""
        if job is None:
            return None

        def stop() -> bool:
            with self._jobs_lock:
                return job in self._cancelled

        return stop

    def _maps(self, predictor, prediction, image_path: Path, maps: tuple[str, ...], should_stop=None) -> list[dict]:
        """Cartes demandées, en images intégrées à la réponse ; rien n'est gardé sur le disque."""
        from src.explainability.lesion_cells import LESION_MODEL, LesionCells
        from src.pipeline.serving import explain, lesion_map, no_colour_warning

        items = []
        with tempfile.TemporaryDirectory(prefix="vh-demo-") as folder:
            out_dir = Path(folder)
            if "zones" in maps:
                path = self.root / LESION_MODEL
                lesions = LesionCells(path) if path.exists() else None
                green = self.root / registry.GREEN_CHECKPOINT
                if lesions is not None and predictor.backbone_name == "convnext" and green.exists():
                    if not hasattr(predictor, "_lesion_tokens"):  # K1 : carte par Green, chargé une fois
                        predictor.attach_lesion_tokens(green)
                reason = "modèle absent" if lesions is None else lesions.incompatibility(predictor.tokens_provenance())
                if reason is None:
                    items.append(lesion_map(predictor, prediction, image_path, out_dir, lesions))
                else:
                    prediction.warnings.append(
                        "Zones suspectes : le modèle de la carte est absent de ce poste."
                        if lesions is None
                        else "Zones suspectes : disponibles pour la rétinopathie seulement."
                    )
            if "occlusion" in maps:
                stop_if_asked(should_stop)
                items += explain(predictor, prediction, image_path, out_dir, limit=1, should_stop=should_stop)
            if (message := no_colour_warning(items)) is not None:
                prediction.warnings.append(message)
            titles = {
                "segmentation": "Zones suspectes : où sont probablement les lésions, pas ce qui fait monter le score",
                "occlusion": "Ce qui compte pour le score",
            }
            return [
                {
                    "title": titles[item["kind"]]
                    + (f" : {item['class']} ({item['why']})" if item["kind"] == "occlusion" else ""),
                    "png": base64.b64encode(Path(item["file"]).read_bytes()).decode("ascii"),
                }
                for item in items
            ]

    def __call__(self, usage: str, image_path: Path, maps: tuple[str, ...] = (), job: str | None = None) -> dict:
        from src.pipeline.inference import DISCLAIMER
        from src.pipeline.referable import apply_referable
        from src.pipeline.serving import MAPS_HIDDEN, POLICY_NOTES, analyse, maps_hidden, recalibrate

        entry = REGISTRY[usage]
        stop = self._stopper(job)

        def compute():
            stop_if_asked(stop)  # arrêtée pendant l'attente : rien n'est calculé
            predictor = self._predictor(usage)
            check, missing = self._check()
            prediction = analyse(predictor, image_path, (missing, entry.warning), check, require_router=bool(missing))
            stop_if_asked(stop)
            if usage == "dr_screening":  # avant les cartes : elles suivent la décision au seuil du site
                recalibrate(prediction, self.site)
                if check is not None:
                    apply_referable(prediction, self._referable(predictor))
            pictures = []
            if maps and maps_hidden(prediction):
                prediction.warnings.append(MAPS_HIDDEN)
            elif maps and not prediction.rejected:
                pictures = self._maps(predictor, prediction, image_path, maps, stop)
            return prediction, pictures

        if job is not None:
            with self._jobs_lock:
                self._jobs.add(job)
        try:
            with self._lock:  # un calcul à la fois : CPU et mémoire du poste
                prediction, pictures = self._run(compute)
        finally:
            if job is not None:
                with self._jobs_lock:
                    self._jobs.discard(job)
                    self._cancelled.discard(job)
        out = prediction.to_dict()
        out["site"] = None if self.site is None or usage != "dr_screening" else self.site.site
        out["maps"] = pictures
        out.update(usage=usage, summary=entry.summary, disclaimer=DISCLAIMER)
        out["policy_note"] = POLICY_NOTES.get(entry.policy)
        return out

    def _referable(self, predictor):
        """Seuil « à adresser » de la tête chargée (src/pipeline/referable.py), ou None."""
        from src.pipeline.referable import find_referable

        provenance = getattr(predictor, "provenance", None) or {}
        head = provenance.get("head_sha256")
        return None if head is None else find_referable(head, root=self.root)

    def patient_available(self) -> bool:
        """Vrai si la règle B est disponible pour le modèle installé."""
        from src.pipeline.patient_decision import PatientRuleUnavailable

        try:
            self.patient(["G"], [None], [False])
        except PatientRuleUnavailable:
            return False
        return True

    def patient(self, eyes: list[str], scores: list[float | None], flagged: list[bool]) -> dict:
        """Décision par patient du dépistage (règle B de `predict.py --patient-eyes`), à partir
        des scores de rétinopathie déjà calculés par la page pour chaque image (None : refusée)."""
        from src.pipeline.inference import DISCLAIMER
        from src.pipeline.patient_decision import load_patient_rule

        entry = REGISTRY["dr_screening"]
        with self._lock:
            if self._patient_rule is None:
                self._patient_rule = load_patient_rule(
                    self.root / entry.head, self.root / entry.thresholds, root=self.root
                )
        out = self._patient_rule.decide(eyes, scores, flagged)
        if self.site is not None and self.site.threshold is not None:
            from src.pipeline.site_calibration import SITE_PATIENT_NOTE

            out["warnings"].append(SITE_PATIENT_NOTE)
        out["disclaimer"] = DISCLAIMER
        return out


def read_image(data: bytes) -> str:
    """Vérifie que les octets sont une image lisible ; renvoie l'extension à utiliser."""
    if not data:
        raise ValueError("aucune image reçue")
    if len(data) > MAX_BYTES:
        raise ValueError(f"image trop lourde (plus de {MAX_BYTES // (1024 * 1024)} Mo)")
    if (error := read_error(io.BytesIO(data))) is not None:
        raise ValueError(error)
    with Image.open(io.BytesIO(data)) as image:
        kind = (image.format or "").lower()
    return {"jpeg": ".jpg", "png": ".png", "tiff": ".tif", "bmp": ".bmp"}.get(kind, ".img")


def local_host(value: str | None) -> bool:
    """Vrai si un en-tête Host ou Origin désigne cette machine (une page d'un autre site ne doit
    pas pouvoir envoyer d'image à la démo)."""
    if not value:
        return False
    try:
        return urlparse(value if "://" in value else f"//{value}").hostname in (HOST, "localhost")
    except ValueError:
        return False


def patient_request(body: bytes) -> tuple[list[str], list[float | None], list[bool]]:
    """Lit {"images": [{"eye": "G"|"D", "score": nombre entre 0 et 1 ou null, "flagged": bool}]}."""
    try:
        images = json.loads(body.decode("utf-8"))["images"]
    except (UnicodeDecodeError, ValueError, KeyError, TypeError):
        raise ValueError('requête invalide : {"images": [...]} attendu') from None
    if not isinstance(images, list) or not 1 <= len(images) <= MAX_PATIENT_IMAGES:
        raise ValueError(f"de 1 à {MAX_PATIENT_IMAGES} images par patient")
    eyes, scores, flagged = [], [], []
    seen = set()
    for item in images:
        if not isinstance(item, dict) or item.get("eye") not in ("G", "D"):
            raise ValueError("œil inconnu (G ou D)")
        digest = item.get("image_sha256")
        if digest is not None:
            if not isinstance(digest, str) or not digest.strip() or digest in seen:
                raise ValueError("Image en double ou empreinte invalide")
            seen.add(digest)
        score = item.get("score")
        if score is not None and (
            isinstance(score, bool) or not isinstance(score, (int, float)) or not 0.0 <= score <= 1.0
        ):
            raise ValueError("score invalide (entre 0 et 1, ou null pour une image refusée)")
        if not isinstance(item.get("flagged", False), bool):
            raise ValueError("flagged : vrai ou faux")
        eyes.append(item["eye"])
        scores.append(None if score is None else float(score))
        flagged.append(item.get("flagged", False))
    return eyes, scores, flagged


def stop_if_asked(should_stop) -> None:
    """Lève `AnalysisCancelled` si l'utilisateur a arrêté l'analyse."""
    if should_stop is not None and should_stop():
        from src.explainability.cancellation import AnalysisCancelled

        raise AnalysisCancelled("analyse arrêtée")


SCRIPT = re.compile(r"<script>(.*?)</script>", re.S)


def content_security_policy(html: str) -> str:
    """Politique de la page : rien d'extérieur, seuls ses propres scripts (empreintes SHA-256).

    Les styles en ligne restent permis ; les images viennent de la page (blob: pour l'aperçu,
    data: pour les cartes) ; les requêtes ne vont qu'au serveur local."""
    hashes = " ".join(
        "'sha256-" + base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() + "'" for s in SCRIPT.findall(html)
    )
    return (
        f"default-src 'none'; script-src {hashes}; style-src 'unsafe-inline'; img-src 'self' blob: data:; "
        "connect-src 'self'; form-action 'none'; frame-ancestors 'none'; base-uri 'none'"
    )


def make_handler(analyze, usages: dict | None = None, patient=None, patient_ready: bool = True, cancel=None):
    """Gestionnaire HTTP de la page. Avec `cancel` (`Analyzer.cancel`), la page peut arrêter une
    analyse : elle envoie `job=<identifiant>` avec l'image, puis POST /annuler?job=<identifiant>."""
    from src.explainability.cancellation import AnalysisCancelled

    usages = USAGES if usages is None else usages

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, kind: str, policy: str | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            if policy is not None:
                self.send_header("Content-Security-Policy", policy)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj: dict) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(), "application/json")

        def _body(self, limit: int, invalid: str, too_big: str | None = None) -> bytes | None:
            """Corps d'une requête POST venue de cette machine, ou None après avoir répondu l'erreur.

            Refuse une page d'un autre site (Host ou Origin), une taille absente ou invalide, puis
            une taille au-delà de `limit` : 413 avec `too_big` si donné, sinon 400 avec `invalid`."""
            origin = self.headers.get("Origin")
            if not local_host(self.headers.get("Host")) or (origin is not None and not local_host(origin)):
                self._json(403, {"error": "requête d'un autre site refusée"})
                return None
            header = self.headers.get("Content-Length", "")
            if not header.isascii() or not header.isdigit():
                self._json(400, {"error": invalid})
                return None
            length = int(header)
            if length > limit:
                if too_big:
                    self._json(413, {"error": too_big})
                else:
                    self._json(400, {"error": invalid})
                return None
            return self.rfile.read(length)

        def do_GET(self):  # noqa: N802 (nom imposé par http.server)
            if urlparse(self.path).path != "/":
                return self._send(404, b"", "text/plain")
            html = page(usages, patient_ready)
            self._send(200, html.encode(), "text/html; charset=utf-8", content_security_policy(html))

        def do_POST(self):  # noqa: N802
            url = urlparse(self.path)
            query = parse_qs(url.query)
            usage = query.get("usage", [""])[0]
            maps = tuple(m for m in MAPS if m in query.get("carte", []))
            if url.path == "/patient":
                return self._patient()
            job = query.get("job", [None])[0]
            if job is not None and not JOB_ID.fullmatch(job):
                return self._json(400, {"error": "identifiant d'analyse invalide"})
            if cancel is None:  # serveur sans arrêt : l'identifiant envoyé par la page est ignoré
                if url.path == "/annuler":
                    return self._json(404, {"error": "arrêt d'une analyse non disponible"})
                job = None
            if url.path == "/annuler":
                if job is None:
                    return self._json(400, {"error": "identifiant d'analyse absent"})
                if self._body(0, "requête invalide") is None:  # même contrôle d'origine qu'une analyse
                    return None
                return self._json(200, {"cancelled": cancel(job)})
            if url.path != "/analyse" or usage not in usages:
                return self._json(400, {"error": "usage inconnu"})
            if usage == "skin" and query.get("dermoscopie") != ["1"]:
                message = DERMOSCOPY_REQUIRED.replace("relancez avec --dermoscopie", "cochez la case « dermatoscope »")
                return self._json(400, {"error": message})
            data = self._body(MAX_BYTES, "taille de l'image absente ou invalide", "image trop lourde")
            if data is None:
                return None
            try:
                suffix = read_image(data)
            except ValueError as error:
                return self._json(400, {"error": str(error)})
            fd, name = tempfile.mkstemp(prefix="vh-demo-", suffix=suffix)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                result = analyze(usage, Path(name), maps) if job is None else analyze(usage, Path(name), maps, job)
            except AnalysisCancelled:
                return self._json(409, {"error": "analyse arrêtée", "cancelled": True})
            except Exception as error:  # message lisible dans la page, détail dans le terminal
                self.log_error("analyse impossible : %r", error)
                return self._json(500, {"error": f"analyse impossible : {error}"})
            finally:
                Path(name).unlink(missing_ok=True)
            result["image"] = "image déposée"  # le chemin temporaire n'a pas de sens pour l'utilisateur
            self._json(200, result)

        def _patient(self):
            if patient is None or "dr_screening" not in usages:
                return self._json(404, {"error": "décision par patient non disponible"})
            body = self._body(MAX_PATIENT_BYTES, "taille de la requête absente ou invalide")
            if body is None:
                return None
            try:
                eyes, scores, flagged = patient_request(body)
            except ValueError as error:
                return self._json(400, {"error": str(error)})
            try:
                result = patient(eyes, scores, flagged)
            except PatientRuleUnavailable as error:
                return self._json(404, {"error": str(error)})
            except Exception as error:
                self.log_error("décision par patient impossible : %r", error)
                return self._json(500, {"error": f"décision par patient impossible : {error}"})
            self._json(200, result)

        def log_message(self, fmt, *args):  # pas de chemin d'image dans le terminal
            sys.stderr.write(f"{self.command} {urlparse(self.path).path} {args[1] if len(args) > 1 else ''}\n")

    return Handler


def page(usages: dict | None = None, patient_ready: bool = True) -> str:
    """Page servie ; sans décision par patient mesurée pour le dépistage servi, pas de choix de l'œil."""
    options = "".join(
        f'<label><input type="radio" name="usage" value="{name}"{" checked" if i == 0 else ""}> {entry.summary}</label>'
        for i, (name, entry) in enumerate((USAGES if usages is None else usages).items())
    )
    html = PAGE_FILE.read_text(encoding="utf-8").replace("{{OPTIONS}}", options)
    return html.replace("{{EYE_HIDDEN}}", "" if patient_ready else " hidden")


def main(argv: list[str] | None = None) -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Racine des têtes, seuils et poids (dépôt)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-modality-check", dest="modality_check", action="store_false")
    parser.add_argument(
        "--precharger",
        action="store_true",
        help="Charger les modèles et le routeur avant d'ouvrir la page (premier résultat sans attente)",
    )
    parser.add_argument(
        "--site-calibration",
        type=Path,
        default=None,
        help=(
            "Recalage du dépistage sur le site (scripts/recaler_site.py) : probabilité recalée et seuil du site. "
            "Seuil recommandé : celui fixé d'avance, qui manque le moins de cas"
        ),
    )
    args = parser.parse_args(argv)
    usages = available_usages(args.root)
    missing = missing_artifacts(args.root)
    if not usages:
        parser.error(
            f"fichiers absents sous {args.root.resolve()} : {', '.join(missing)}. Lancer depuis la racine du "
            "dépôt (têtes et seuils suivis par Git, poids dans third_party/) ou indiquer --root."
        )
    if missing:
        print("Installation partielle. Fichiers absents : " + ", ".join(missing), file=sys.stderr)
    from src.pipeline.artifacts import MANIFEST, verify

    profiles = [name for name in usages if name in MANIFEST["profiles"]]
    for name in ("router", "patient", "grade", "maps"):
        if name != "router" and "dr_screening" not in usages:
            continue
        if name == "router" and not args.modality_check:
            continue
        if all((args.root / p).is_file() for p in MANIFEST["profiles"][name]):
            profiles.append(name)
        else:
            print(f"Fonction indisponible — {name}", file=sys.stderr)
    if errors := verify(args.root, profiles):
        parser.error("\n".join(errors))
    site = None
    if args.site_calibration is not None:
        from src.models.classifier_head import head_sha256
        from src.pipeline.site_calibration import SiteCalibration

        if "dr_screening" not in usages:
            parser.error("--site-calibration exige le modèle de dépistage")
        head = torch.load(args.root / REGISTRY["dr_screening"].head, map_location="cpu", weights_only=True)
        try:
            site = SiteCalibration(args.site_calibration, head_sha256(head["state_dict"]))
        except ValueError as error:
            parser.error(f"--site-calibration : {error}")
    analyzer = Analyzer(args.device, args.modality_check, root=args.root, site=site)
    if args.precharger:
        print("Chargement des modèles…", file=sys.stderr)
        for name, seconds in analyzer.preload(usages).items():
            print(f"  {name} : {seconds:.1f} s", file=sys.stderr)
    router_ready = args.modality_check and all((args.root / p).is_file() for p in (ROUTER_HEAD, ROUTER_CHECKPOINT))
    ready = "dr_screening" in usages and router_ready and analyzer.patient_available()
    if "dr_screening" in usages and not ready:
        print("Décision patient indisponible. Vérifier le routeur et le rapport de la règle B.", file=sys.stderr)
    server = ThreadingHTTPServer(
        (HOST, args.port),
        make_handler(analyzer, usages, analyzer.patient if ready else None, ready, analyzer.cancel),
    )
    print(f"Démo sur http://{HOST}:{args.port} (Ctrl+C pour arrêter)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
