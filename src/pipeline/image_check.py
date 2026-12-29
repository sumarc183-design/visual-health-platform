"""Image lisible ou non, avant tout calcul (Pillow seul : la démo se charge sans torch ni OpenCV)."""

from __future__ import annotations

from PIL import Image

HIGH_DEPTH_MODES = ("I", "F")  # I;16, I;16B, I, F : plus de 8 bits par pixel en niveaux de gris


def read_error(source) -> str | None:
    """Raison pour laquelle une image ne peut pas être analysée (chemin ou fichier ouvert), sinon None.
    Décode l'image entière : un fichier tronqué est vu ici, pas au milieu du calcul. Le gris à plus
    de 8 bits est refusé : `convert("RGB")` sature ses pixels à 255 et l'échelle d'origine est inconnue."""
    try:
        with Image.open(source) as image:
            if image.mode.startswith(HIGH_DEPTH_MODES):
                return "image en niveaux de gris à plus de 8 bits, non prise en charge : la convertir en 8 bits"
            image.load()
    except FileNotFoundError:
        return "fichier introuvable"
    except Image.DecompressionBombError:
        limit = Image.MAX_IMAGE_PIXELS * 2 // 1_000_000
        return f"image trop grande (plus de {limit} millions de pixels) : la réduire avant l'analyse"
    except (OSError, SyntaxError, ValueError):
        return "fichier illisible comme image"
    return None
