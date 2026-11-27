"""Dataset PAPILA (Hospital General Universitario Reina Sofía, Murcie) : confirmation externe
secondaire de la tête glaucome (`docs/plans/glaucome.md`). Rien n'y est appris.

488 fonds d'œil, les deux yeux de 244 patients. Diagnostic posé **par œil** (0 sain,
1 glaucome, 2 suspect) dans `ClinicalData/patient_data_od.xlsx` (œil droit) et
`patient_data_os.xlsx` (œil gauche). Licence CC BY 4.0 ; citer l'article
(doi:10.1038/s41597-022-01388-1), pas le dépôt figshare.

Structure attendue : <root>/ClinicalData/patient_data_{od,os}.xlsx et
<root>/FundusImages/RET<id><OD|OS>.jpg, où <id> est l'identifiant « #002 » sans le dièse.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from .fundus_preprocess import load_fundus_image

CLASS_NAMES = ["glaucoma"]
# Diagnostic PAPILA -> étiquette du projet : 1 glaucome, 0 sain, -1 suspect.
DIAGNOSIS = {0: 0, 1: 1, 2: -1}
HEADER_ROWS = 3  # deux lignes d'en-tête puis la ligne « ID »


def read_eye_table(path: Path, eye: str) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None, skiprows=HEADER_ROWS)
    header = pd.read_excel(path, header=None, nrows=1).iloc[0]
    column = int(header[header == "Diagnosis"].index[0])
    ids = raw[0].astype(str).str.lstrip("#").str.strip()
    diagnosis = pd.to_numeric(raw[column], errors="raise").astype(int)
    if not diagnosis.isin(list(DIAGNOSIS)).all():
        raise ValueError(f"{path} : diagnostic hors de 0/1/2")
    return pd.DataFrame({"patient": ids, "eye": eye, "papila_diagnosis": diagnosis})


class PAPILADataset(Dataset):
    def __init__(self, root: str | Path, image_size: int = 224, preprocess: str = "crop-mask"):
        self.root = Path(root)
        self.image_size = image_size
        self.preprocess = preprocess
        self.class_names = CLASS_NAMES
        clinical = self.root / "ClinicalData"
        df = pd.concat(
            [
                read_eye_table(clinical / "patient_data_od.xlsx", "OD"),
                read_eye_table(clinical / "patient_data_os.xlsx", "OS"),
            ],
            ignore_index=True,
        )
        df["file"] = "RET" + df["patient"] + df["eye"] + ".jpg"
        if df["file"].duplicated().any():
            raise ValueError("PAPILA : image en double dans les tableaux cliniques")
        missing = [f for f in df["file"] if not (self.root / "FundusImages" / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} images absentes de {self.root / 'FundusImages'} (ex. {missing[0]})"
            )
        df["label"] = df["papila_diagnosis"].map(DIAGNOSIS)
        df["glaucoma"] = (df["label"] == 1).astype(int)
        df["diagnosis"] = df["papila_diagnosis"]
        self.df = df.sort_values("file").reset_index(drop=True)

    @property
    def image_keys(self) -> list[str]:
        return [f"papila/{f}" for f in self.df["file"]]

    @property
    def groups(self) -> list[str]:
        """Patient : les deux yeux sont liés (unité du bootstrap)."""
        return self.df["patient"].tolist()

    def image_path(self, idx: int) -> Path:
        return self.root / "FundusImages" / self.df.iloc[idx]["file"]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        image = load_fundus_image(self.image_path(idx), self.image_size, self.preprocess)
        labels = torch.tensor(self.df.iloc[idx][self.class_names].to_numpy(dtype="float32"))
        return image, labels
