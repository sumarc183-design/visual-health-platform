"""Dataset AIROGS Lite (jeu de développement, Rotterdam EyePACS) : apprentissage de la tête
glaucome (`docs/plans/glaucome.md`, validé le 27 nov. 2026).

15 000 fonds d'œil étiquetés « glaucome à adresser » (RG) ou non (NRG), 1 500 RG. Zenodo,
doi:10.5281/zenodo.7056954, CC BY-NC-ND 4.0. Aucun identifiant de patient : chaque image est
son propre groupe, et le découpage se fait par image (réserve écrite dans le plan).

Les images viennent d'EyePACS, présent dans le pré-entraînement de RETFound : AIROGS sert à
apprendre, jamais de preuve.

Structure attendue : <root>/dev_labels.csv (aimi_id, class) et <root>/cfp/<aimi_id>.jpg.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from .fundus_preprocess import load_fundus_image

CLASS_NAMES = ["glaucoma"]
LABELS = {"NRG": 0, "RG": 1}


class AIROGSDataset(Dataset):
    def __init__(self, root: str | Path, image_size: int = 224, preprocess: str = "crop-mask"):
        self.root = Path(root)
        self.image_size = image_size
        self.preprocess = preprocess
        self.class_names = CLASS_NAMES
        df = pd.read_csv(self.root / "dev_labels.csv")
        if not {"aimi_id", "class"} <= set(df.columns):
            raise ValueError(f"{self.root / 'dev_labels.csv'} : colonnes aimi_id et class attendues")
        unknown = set(df["class"]) - set(LABELS)
        if unknown:
            raise ValueError(f"classes inconnues : {sorted(unknown)} (attendu : RG, NRG)")
        if df["aimi_id"].duplicated().any():
            raise ValueError("aimi_id en double")
        missing = [i for i in df["aimi_id"] if not (self.root / "cfp" / f"{i}.jpg").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images absentes de {self.root / 'cfp'} (ex. {missing[0]})")
        df["glaucoma"] = df["class"].map(LABELS).astype(int)
        df["diagnosis"] = df["glaucoma"]
        self.df = df.reset_index(drop=True)

    @property
    def image_keys(self) -> list[str]:
        return [f"airogs/{i}" for i in self.df["aimi_id"]]

    @property
    def groups(self) -> list[str]:
        """Pas d'identifiant patient : une image = un groupe."""
        return [str(i) for i in self.df["aimi_id"]]

    def image_path(self, idx: int) -> Path:
        return self.root / "cfp" / f"{self.df.iloc[idx]['aimi_id']}.jpg"

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        image = load_fundus_image(self.image_path(idx), self.image_size, self.preprocess)
        labels = torch.tensor(self.df.iloc[idx][self.class_names].to_numpy(dtype="float32"))
        return image, labels
