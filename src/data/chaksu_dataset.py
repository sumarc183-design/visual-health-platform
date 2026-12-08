"""Dataset Chákṣu IMAGE (Manipal et IISc, Inde) : test final de la tête glaucome v2
(`docs/plans/glaucome_v2.md`). Rien n'y est appris.

1 345 fonds d'œil, trois appareils (Remidio sur téléphone, Forus, Bosch à main). Étiquette par
image : « glaucome suspecté » si au moins trois ophtalmologues sur cinq le disent, d'après la
photo. CC BY 4.0 (doi:10.6084/m9.figshare.20123135 ; article doi:10.1038/s41597-023-01943-4).

Le découpage Train/Test des auteurs n'est pas utilisé : les deux dossiers sont réunis.
Structure attendue : <root>/<Train|Test>/1.0_Original_Fundus_Images/<appareil>/ et
<root>/<Train|Test>/6.0_Glaucoma_Decision/Glaucoma_Decision_Comparison_<appareil>_majority.csv.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from .fundus_preprocess import load_fundus_image

CLASS_NAMES = ["glaucoma"]
SPLITS, DEVICES = ("Train", "Test"), ("Bosch", "Forus", "Remidio")
MAJORITY = 3  # sur cinq experts


def read_device(root: Path, split: str, device: str) -> pd.DataFrame:
    """Une ligne par image présente ; le tableau Bosch liste les deux découpages à la fois."""
    folder = root / split / "1.0_Original_Fundus_Images" / device
    table = pd.read_csv(
        root / split / "6.0_Glaucoma_Decision" / f"Glaucoma_Decision_Comparison_{device}_majority.csv",
        encoding="utf-8-sig",
    )
    experts = [c for c in table.columns if c.startswith("Expert")]
    if len(experts) != 5:
        raise ValueError(f"Chákṣu {split}/{device} : {len(experts)} experts au lieu de 5")
    known = table[experts].apply(lambda c: c.str.startswith("GLAUCOMA") | (c == "NORMAL"))
    if not known.to_numpy().all():
        raise ValueError(f"Chákṣu {split}/{device} : décision d'expert inconnue")
    votes = table[experts].apply(lambda c: c.str.startswith("GLAUCOMA")).sum(axis=1)
    stems = table["Images"].str.split(r"\.(?:tif|jpg|png)-", regex=True, n=1).str[0]
    if stems.duplicated().any():
        raise ValueError(f"Chákṣu {split}/{device} : image en double dans le tableau")
    by_stem = dict(zip(stems, votes, strict=True))
    files = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    unlabelled = [f for f in files if Path(f).stem not in by_stem]
    if unlabelled:
        raise ValueError(f"Chákṣu {split}/{device} : {len(unlabelled)} images sans étiquette (ex. {unlabelled[0]})")
    return pd.DataFrame(
        {"split": split, "device": device, "file": files, "votes": [int(by_stem[Path(f).stem]) for f in files]}
    )


def patient_of(row: pd.Series) -> str:
    """Patient quand le nom le donne (Bosch, « P10_Image2 »), sinon l'image elle-même."""
    stem = Path(row["file"]).stem
    if row["device"] == "Bosch" and stem.startswith("P") and "_" in stem:
        return f"Bosch/{stem.split('_')[0]}"
    return f"{row['split']}/{row['device']}/{stem}"


class ChaksuDataset(Dataset):
    def __init__(self, root: str | Path, image_size: int = 224, preprocess: str = "crop-mask"):
        self.root = Path(root)
        self.image_size = image_size
        self.preprocess = preprocess
        self.class_names = CLASS_NAMES
        df = pd.concat([read_device(self.root, s, d) for s in SPLITS for d in DEVICES], ignore_index=True)
        df["glaucoma"] = (df["votes"] >= MAJORITY).astype(int)
        df["diagnosis"] = df["glaucoma"]
        df["patient"] = df.apply(patient_of, axis=1)
        self.df = df

    @property
    def image_keys(self) -> list[str]:
        return [f"chaksu/{r.split}/{r.device}/{r.file}" for r in self.df.itertuples()]

    @property
    def groups(self) -> list[str]:
        return self.df["patient"].tolist()

    def image_path(self, idx: int) -> Path:
        row = self.df.iloc[idx]
        return self.root / row["split"] / "1.0_Original_Fundus_Images" / row["device"] / row["file"]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        image = load_fundus_image(self.image_path(idx), self.image_size, self.preprocess)
        labels = torch.tensor(self.df.iloc[idx][self.class_names].to_numpy(dtype="float32"))
        return image, labels
