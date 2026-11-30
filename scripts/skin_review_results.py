#!/usr/bin/env python3
"""Lecture descriptive de la relecture dermatologue (zone « à revoir » du mélanome).

Protocole : `docs/plans/relecture_dermatologue.md`, section « Lecture des réponses ». Aucun
critère de réussite. On lève l'aveugle avec la clé (`reports/skin_review_cle.csv`, non
versionnée) et on rapporte :
- la part de « non » à Q1 dans le groupe A (zone « à revoir ») et le groupe B (hors zone),
  avec un IC de Wilson à 95 % ;
- Q2 croisée avec le diagnostic de la base (mélanome ou non), telle quelle.

Seules les réponses oui/non sont publiées (`results/skin_review_judgments.csv`), sans
commentaire ni identifiant d'image. Le fichier reçu reste dans `prive/`.

Exemple :
    python scripts/skin_review_results.py --answers prive/relecture_dermatologue/fiche_recue.csv
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

ANSWERS = ("oui", "non")
Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """IC de Wilson d'une proportion k/n."""
    if n == 0:
        raise ValueError("effectif nul")
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def load(answers: Path, key: Path) -> pd.DataFrame:
    a = pd.read_csv(answers, dtype=str, encoding="utf-8-sig")
    k = pd.read_csv(key, dtype={"case": str})
    a["cas"] = a["cas"].str.zfill(2)
    for col in ("Q1_conclure_seul", "Q2_ecarter_melanome"):
        a[col] = a[col].str.strip().str.lower()
        bad = sorted(set(a[col]) - set(ANSWERS))
        if bad:
            raise ValueError(f"{col} : réponses inattendues {bad}")
    if sorted(a["cas"]) != sorted(k["case"]) or a["cas"].duplicated().any():
        raise ValueError("les cas de la fiche ne correspondent pas à la clé")
    m = k.merge(a, left_on="case", right_on="cas", validate="one_to_one")
    return m[["case", "group", "melanome", "Q1_conclure_seul", "Q2_ecarter_melanome"]].sort_values("case")


def summarise(m: pd.DataFrame) -> dict:
    q1 = {}
    for g, d in m.groupby("group"):
        k, n = int((d["Q1_conclure_seul"] == "non").sum()), len(d)
        lo, hi = wilson(k, n)
        q1[g] = {"non": k, "n": n, "part_non": round(k / n, 4), "wilson_95": [round(lo, 4), round(hi, 4)]}
    q2 = {}
    for mel, d in m.groupby("melanome"):
        q2["melanome" if mel == 1 else "autre"] = {
            "oui": int((d["Q2_ecarter_melanome"] == "oui").sum()),
            "non": int((d["Q2_ecarter_melanome"] == "non").sum()),
        }
    q2_by_group = {}
    for (g, mel), d in m.groupby(["group", "melanome"]):
        q2_by_group[f"{g}_{'melanome' if mel == 1 else 'autre'}"] = {
            "oui": int((d["Q2_ecarter_melanome"] == "oui").sum()),
            "n": len(d),
        }
    return {"q1_non_par_groupe": q1, "q2_par_diagnostic": q2, "q2_par_groupe_et_diagnostic": q2_by_group}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--key", type=Path, default=Path("reports/skin_review_cle.csv"))
    parser.add_argument("--out-csv", type=Path, default=Path("results/skin_review_judgments.csv"))
    parser.add_argument("--out-json", type=Path, default=Path("results/skin_review.json"))
    args = parser.parse_args()
    for out in (args.out_csv, args.out_json):
        if out.exists():
            raise SystemExit(f"{out} existe déjà : lecture unique, rien n'est réécrit")
    m = load(args.answers, args.key)
    m.rename(columns={"case": "cas", "group": "groupe"}).to_csv(args.out_csv, index=False, lineterminator="\n")
    result = {
        "plan": "docs/plans/relecture_dermatologue.md (lecture descriptive, sans critère)",
        "relecteur": "dermatologue relecteur (un seul lecteur)",
        "groupes": "A : zone « à revoir » (5 mélanomes, 5 autres) ; B : hors zone (5 mélanomes, 5 autres)",
        "provenance": "saisie aidée par un outil ; confirmation écrite du relecteur que les réponses sont son jugement",
        **summarise(m),
    }
    args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
