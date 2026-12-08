"""Dataset HYGD (Hillel Yaffe Medical Center, Hadera, Israël) : confirmation externe de la tête
glaucome et de l'adaptation du seuil (`docs/plans/glaucome_hygd.md`). Rien n'y est appris.

747 fonds d'œil de 288 patients, un seul appareil (Topcon DRI OCT Triton, 45°). Étiquette par
image (GON+ ou GON-), posée sur un examen complet : pression, OCT, champ visuel et au moins un
an de suivi. Licence ODC-By 1.0 (PhysioNet, version 1.1.0, doi:10.13026/m92s-0z95).

Structure attendue : <root>/Labels.csv et <root>/Images/<patient>_<numéro>.jpg.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from .fundus_preprocess import load_fundus_image

CLASS_NAMES = ["glaucoma"]
LABELS = {"GON-": 0, "GON+": 1}


class HYGDDataset(Dataset):
    def __init__(self, root: str | Path, image_size: int = 224, preprocess: str = "crop-mask"):
        self.root = Path(root)
        self.image_size = image_size
        self.preprocess = preprocess
        self.class_names = CLASS_NAMES
        raw = pd.read_csv(self.root / "Labels.csv", dtype={"Patient": str})
        if not raw["Label"].isin(list(LABELS)).all():
            raise ValueError("HYGD : étiquette hors de GON+/GON-")
        df = pd.DataFrame({"file": raw["Image Name"], "patient": raw["Patient"], "glaucoma": raw["Label"].map(LABELS)})
        if df["file"].duplicated().any():
            raise ValueError("HYGD : image en double dans Labels.csv")
        if (df["file"].str.split("_").str[0] != df["patient"]).any():
            raise ValueError("HYGD : patient du nom de fichier différent de celui de Labels.csv")
        missing = [f for f in df["file"] if not (self.root / "Images" / f).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images absentes de {self.root / 'Images'} (ex. {missing[0]})")
        df["diagnosis"] = df["glaucoma"]
        self.df = df.sort_values("file").reset_index(drop=True)

    @property
    def image_keys(self) -> list[str]:
        return [f"hygd/{f}" for f in self.df["file"]]

    @property
    def groups(self) -> list[str]:
        """Patient (1 à 14 images chacun) : unité du découpage et du bootstrap."""
        return self.df["patient"].tolist()

    def image_path(self, idx: int) -> Path:
        return self.root / "Images" / self.df.iloc[idx]["file"]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        image = load_fundus_image(self.image_path(idx), self.image_size, self.preprocess)
        labels = torch.tensor(self.df.iloc[idx][self.class_names].to_numpy(dtype="float32"))
        return image, labels
