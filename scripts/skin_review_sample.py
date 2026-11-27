#!/usr/bin/env python3
"""Échantillon en aveugle pour la relecture par un dermatologue (zone « à revoir » du mélanome).

Protocole : `docs/plans/relecture_dermatologue.md` (principe accordé par le tuteur le 26 nov.
2026). Relecture descriptive, sans critère.

Tirage fixe (graine 42) sur MILK10k en dermoscopie, avec les scores archivés de la tête servie P
(`results/panderm_snapshot_milk10k.npz`) et la zone servie (`src/pipeline/review_band.py`) :
- groupe A : 10 lésions dans la zone « à revoir » (5 mélanomes, 5 autres) ;
- groupe B : 10 lésions hors zone (5 mélanomes, 5 autres).
Les 20 cas sont mélangés et numérotés 01 à 20. Le relecteur reçoit `reports/skin_review/`
(images, fiche, notice) ; la correspondance va dans `reports/skin_review_cle.csv`, à ne pas
envoyer.

Exemple :
    python scripts/skin_review_sample.py --milk-root data/raw/milk10k
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.registry import REGISTRY  # noqa: E402
from src.pipeline.review_band import MESSAGE, load_review_band  # noqa: E402

SEED = 42
PER_GROUP = 10
MEL = 0
QUESTIONS = (
    "Q1 : sur cette image seule, pourriez-vous conclure sans autre avis ni examen ? (oui / non)",
    "Q2 : faut-il écarter un mélanome (exérèse, biopsie ou surveillance rapprochée) ? (oui / non)",
)
LIMIT = (
    "Moins fiable pour le mélanome chez les patients de 40 ans ou moins et sur peau plus foncée ; "
    "non évaluée sur peau très foncée."
)


def draw(in_band: np.ndarray, melanoma: np.ndarray, per_group: int = PER_GROUP, seed: int = SEED) -> pd.DataFrame:
    """Indices tirés par groupe et par strate (moitié mélanomes, moitié autres), puis mélangés ;
    `case` numérote les cas dans l'ordre montré."""
    rng = np.random.default_rng(seed)
    melanoma = np.asarray(melanoma).astype(bool)
    half = per_group // 2
    picks, groups = [], []
    for name, members in (("A", in_band), ("B", ~in_band)):
        for stratum, size in ((melanoma, half), (~melanoma, per_group - half)):
            picks.append(rng.choice(np.flatnonzero(members & stratum), size, replace=False))
            groups += [name] * size
    table = pd.DataFrame({"index": np.concatenate(picks), "group": groups})
    table = table.iloc[rng.permutation(len(table))].reset_index(drop=True)
    table.insert(0, "case", [f"{i + 1:02d}" for i in range(len(table))])
    return table


def notice(n: int) -> str:
    return "\n".join(
        [
            "Relecture de cas de dermoscopie (projet de recherche Visual Health, non commercial)",
            "",
            f"{n} images numérotées, à relire dans l'ordre, sans revenir en arrière.",
            "Aucune autre information n'est fournie (ni âge, ni sexe, ni site, ni résultat du modèle).",
            "",
            "Pour chaque cas, dans fiche_relecture.csv :",
            *(f"  {q}" for q in QUESTIONS),
            "",
            "Puis, une fois tous les cas relus :",
            f"  Q3 : ce message est-il compréhensible et adapté ? Que changeriez-vous ?\n     « {MESSAGE} »",
            f"  Q4 : cette limite d'usage est-elle bien formulée ? En manque-t-il une ?\n     « {LIMIT} »",
            "",
            "Les réponses sont publiées telles quelles, sous « dermatologue relecteur ».",
            "",
            "Images : MILK10k (MILK study team, ISIC), licence CC BY-NC 4.0.",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--milk-root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=Path("results/panderm_snapshot_milk10k.npz"))
    parser.add_argument("--out", type=Path, default=Path("reports/skin_review"))
    parser.add_argument("--key", type=Path, default=Path("reports/skin_review_cle.csv"))
    args = parser.parse_args()

    skin = REGISTRY["skin"]
    band = load_review_band(skin.head, skin.thresholds)
    with np.load(args.snapshot) as z:
        keys = [k.split("/", 1)[1] for k in z["keys"]]
        p = z["scores_P"][:, MEL].astype(np.float64)
        y = z["targets"][:, MEL].astype(int)
    in_band = np.array([band.check(x)["to_review"] for x in p])
    table = draw(in_band, y == 1)
    images = {f.stem: f for f in (args.milk_root / "images").glob("*.jpg")}

    if args.out.exists():
        raise FileExistsError(f"{args.out} existe déjà : ne pas écraser un échantillon déjà envoyé")
    args.out.mkdir(parents=True)
    for row in table.itertuples():
        shutil.copyfile(images[keys[row.index]], args.out / f"cas_{row.case}.jpg")
    pd.DataFrame({"cas": table["case"], "Q1_conclure_seul": "", "Q2_ecarter_melanome": "", "commentaire": ""}).to_csv(
        args.out / "fiche_relecture.csv", index=False, encoding="utf-8-sig"
    )
    (args.out / "LISEZMOI.txt").write_text(notice(len(table)) + "\n", encoding="utf-8")

    key = table.assign(
        isic_id=[keys[i] for i in table["index"]],
        score_mel=p[table["index"]],
        melanome=y[table["index"]],
        threshold=band.threshold,
        width_logit=band.width,
    ).drop(columns="index")
    key.to_csv(args.key, index=False, encoding="utf-8")
    print(f"{len(table)} cas dans {args.out} ; correspondance (à garder) : {args.key}")
    mel = key.groupby("group")["melanome"].sum()
    print(f"zone : {int(in_band.sum())} lésions sur {len(p)} ; mélanomes tirés : A {mel['A']}, B {mel['B']}")


if __name__ == "__main__":
    main()
