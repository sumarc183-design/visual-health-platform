"""Image non lue : refusée avec une raison, jamais analysée de travers."""

import io

import numpy as np
import pytest
from PIL import Image

from src.pipeline.image_check import read_error


def test_ordinary_images_are_accepted(tmp_path):
    array = np.random.default_rng(0).integers(0, 255, (40, 50, 3), dtype=np.uint8)
    for mode in ("RGB", "RGBA", "L", "P"):
        path = tmp_path / f"{mode}.png"
        Image.fromarray(array).convert(mode).save(path)
        assert read_error(path) is None
        assert read_error(io.BytesIO(path.read_bytes())) is None


def test_missing_broken_and_truncated_files_have_a_reason(tmp_path):
    assert "introuvable" in read_error(tmp_path / "absente.png")
    broken = tmp_path / "cassee.jpg"
    broken.write_bytes(b"pas une image")
    assert "illisible" in read_error(broken)
    whole = tmp_path / "entiere.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (80, 80, 3), dtype=np.uint8)).save(whole)
    truncated = tmp_path / "tronquee.png"
    truncated.write_bytes(whole.read_bytes()[:2000])
    assert "illisible" in read_error(truncated)


@pytest.mark.parametrize("dtype, ext", [(np.uint16, "png"), (np.uint16, "tif"), (np.float32, "tif")])
def test_grey_images_deeper_than_8_bits_are_refused(tmp_path, dtype, ext):
    """`convert("RGB")` les saturait à 255 : un score sortait sur une image presque blanche."""
    path = tmp_path / f"gris.{ext}"
    Image.fromarray(np.full((40, 40), 20000, dtype=dtype)).save(path)
    assert "8 bits" in read_error(path)


def test_oversized_image_is_refused_as_too_large(tmp_path, monkeypatch):
    """Image au-delà de la limite de Pillow (bombe de décompression) : « trop grande », pas « illisible »
    (liste J90, point 30). Limite abaissée pour garder le test léger."""
    from PIL import Image

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    big = tmp_path / "grande.png"
    Image.new("L", (100, 100)).save(big)
    assert "trop grande" in read_error(big)
