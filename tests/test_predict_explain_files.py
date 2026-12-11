"""Constat F2 (audit du 20 nov. 2026) : une carte d'explication par image, sans écrasement."""

from types import SimpleNamespace

import numpy as np
import torch

from predict import NO_COLOUR_MESSAGE, explain, map_name, no_colour_warning


class FakePredictor:
    """Prédicteur synthétique : la carte dépend de l'image demandée."""

    def explain(self, image, name):
        value = float(len(str(image)))
        heat = np.zeros((8, 8))
        heat[: int(value) % 8 + 1] = 1.0
        return {"image": torch.full((3, 8, 8), 0.5), "heat": heat, "logit": value, "patch": 2, "stride": 1}


def _prediction():
    return SimpleNamespace(findings={"DR": {"probability": 0.9, "decision": "positif"}})


def test_same_stem_in_two_folders_or_extensions_gives_distinct_maps(tmp_path):
    out = tmp_path / "maps"
    images = [tmp_path / "a" / "photo.jpg", tmp_path / "b" / "photo.jpg", tmp_path / "a" / "photo.png"]
    items = [explain(FakePredictor(), _prediction(), img, out, limit=1)[0] for img in images]
    files = [it["file"] for it in items]
    assert len(set(files)) == 3
    assert len(list(out.iterdir())) == 3
    assert all(it["logit"] == float(len(str(img))) for it, img in zip(items, images, strict=True))


def test_rerun_on_same_image_replaces_only_its_own_map(tmp_path):
    out = tmp_path / "maps"
    img, other = tmp_path / "a" / "photo.jpg", tmp_path / "b" / "photo.jpg"
    first = explain(FakePredictor(), _prediction(), img, out, limit=1)[0]["file"]
    explain(FakePredictor(), _prediction(), other, out, limit=1)
    again = explain(FakePredictor(), _prediction(), img, out, limit=1)[0]["file"]
    assert first == again
    assert len(list(out.iterdir())) == 2


def test_map_name_is_readable_and_stable(tmp_path):
    name = map_name(tmp_path / "Photo.JPG", "MEL")
    assert name.startswith("Photo_jpg_") and name.endswith("_MEL.png")
    assert name == map_name(tmp_path / "Photo.JPG", "MEL")


def test_warning_when_the_lesion_map_colours_nothing():
    occlusion = {"kind": "occlusion"}
    assert no_colour_warning([occlusion, {"kind": "segmentation", "coloured_cells": 0}]) == NO_COLOUR_MESSAGE
    assert no_colour_warning([occlusion, {"kind": "segmentation", "coloured_cells": 3}]) is None
    assert no_colour_warning([occlusion, {"kind": "segmentation", "coloured_cells": None}]) is None  # v1, sans plancher
    assert no_colour_warning([occlusion]) is None
