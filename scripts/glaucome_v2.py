#!/usr/bin/env python3
"""Tête glaucome v2, apprise sur plusieurs sites (plan `docs/plans/glaucome_v2.md`).

Deux étapes, dans cet ordre, avec un commit entre les deux :

1. `selection` : bases déjà lues seulement (AIROGS, ODIR, PAPILA, HYGD). Six variantes (deux
   modèles figés, trois façons d'apprendre) jugées en laissant un site de côté : AUROC moyenne
   sur PAPILA et HYGD, chacune absente de l'apprentissage. ODIR laissée de côté est rapportée,
   sans compter (vue par Green en pré-entraînement). La meilleure variante est réapprise sur les
   quatre bases. Sortie : `results/glaucome_v2_selection.json` ; tête locale, hors du dépôt.
2. `test` : un seul passage sur Chákṣu, jamais lue. Tête v2 contre tête du 27 novembre, mêmes
   images.

    python scripts/glaucome_v2.py selection --plan-valide AAAA-MM-JJ --papila-root <PAPILA>
    python scripts/glaucome_v2.py test --plan-valide AAAA-MM-JJ --papila-root <PAPILA>
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.glaucoma_head import HEAD as HEAD_V1  # noqa: E402
from scripts.glaucoma_head import RESULT as RESULT_V1  # noqa: E402
from scripts.glaucoma_head import airogs_table, confirm, cross_pairs, odir_table, papila_table  # noqa: E402
from src.data.chaksu_dataset import ChaksuDataset  # noqa: E402
from src.data.hygd_dataset import HYGDDataset  # noqa: E402
from src.eval.decision import choose_threshold  # noqa: E402
from src.eval.duplicates import independent_groups  # noqa: E402
from src.eval.metrics import auroc_ci, paired_bootstrap_diff  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.classifier_head import fit_head, head_sha256, sigmoid_scores  # noqa: E402
from src.models.embedding_cache import load_embeddings  # noqa: E402

PLAN = "docs/plans/glaucome_v2.md"
PROPOSED = date(2026, 12, 8)
SEED, TARGET = 42, 0.90
BACKBONES = ("retfound", "green")
TRAININGS = ("airogs", "reunies", "equilibrees")
HELD_OUT, REPORTED = ("papila", "hygd"), ("odir",)
CELL = 3000  # « equilibrees » : images par site et par classe
MILESTONE, GOAL = 0.75, 0.80
SELECTION = Path("results/glaucome_v2_selection.json")
RESULT = Path("results/glaucome_v2_chaksu.json")
HEAD_V2 = Path("results/glaucoma_head_v2.pt")

Site = tuple[np.ndarray, np.ndarray, list[str]]  # embeddings, étiquettes 0/1, patients


def training_set(sites: dict[str, Site], training: str, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """« airogs » : AIROGS seule ; « reunies » : toutes les bases mises bout à bout ;
    « equilibrees » : même nombre d'images par site et par classe, pour que l'appareil d'un
    site ne suffise pas à prédire le glaucome."""
    if training == "airogs":
        return sites["airogs"][0], sites["airogs"][1]
    if training == "reunies":
        return np.concatenate([s[0] for s in sites.values()]), np.concatenate([s[1] for s in sites.values()])
    if training != "equilibrees":
        raise ValueError(f"apprentissage inconnu : {training!r}")
    rng = np.random.default_rng(seed)
    X, y = [], []
    for features, labels, _ in sites.values():
        for value in (0, 1):
            rows = np.flatnonzero(labels == value)
            chosen = rng.choice(rows, size=CELL, replace=len(rows) < CELL)
            X.append(features[chosen])
            y.append(labels[chosen])
    return np.concatenate(X), np.concatenate(y)


def fit(sites: dict[str, Site], training: str) -> torch.nn.Module:
    X, y = training_set(sites, training)
    with contextlib.redirect_stdout(io.StringIO()):
        return fit_head(X.astype(np.float32), y[:, None].astype(np.float32), seed=SEED)


def leave_site_out(sites: dict[str, Site], training: str) -> dict[str, np.ndarray]:
    """Scores de chaque site externe par une tête qui ne l'a pas vu."""
    out = {}
    for held in (*HELD_OUT, *REPORTED):
        head = fit({name: s for name, s in sites.items() if name != held}, training)
        out[held] = sigmoid_scores(head, sites[held][0])[:, 0]
    return out


def select(by_backbone: dict[str, dict[str, Site]]) -> tuple[dict, torch.nn.Module]:
    variants, scores = [], {}
    for backbone in BACKBONES:
        for training in TRAININGS:
            sites = by_backbone[backbone]
            p = leave_site_out(sites, training)
            aurocs = {h: auroc_ci(sites[h][1], p[h], sites[h][2], seed=SEED) for h in p}
            name = f"{backbone}/{training}"
            scores[name] = p
            mean = float(np.mean([aurocs[h]["auroc"] for h in HELD_OUT]))
            variants.append({"variant": name, "mean_auroc_held_out": mean, "by_site": aurocs})
    best = max(variants, key=lambda v: v["mean_auroc_held_out"])  # égalité : la première de la liste
    backbone, training = best["variant"].split("/")
    sites = by_backbone[backbone]
    y = np.concatenate([sites[h][1] for h in HELD_OUT])
    p = np.concatenate([scores[best["variant"]][h] for h in HELD_OUT])
    head = fit(sites, training)
    report = {
        "variants": variants,
        "chosen": best["variant"],
        "threshold": choose_threshold(y, p, "sensitivity", TARGET),
        "threshold_from": f"sensibilité {TARGET} sur {' et '.join(HELD_OUT)}, sites laissés de côté",
        "head_sha256": head_sha256(head.state_dict()),
    }
    return report, head


def evaluate(y, groups, devices, p_v1, p_v2, threshold_v1: float, threshold_v2: float) -> dict:
    """Tête v2 contre tête v1 sur les mêmes images ; palier, objectif et règle de remplacement."""
    v2 = confirm(y, p_v2, groups, threshold_v2)
    gain = paired_bootstrap_diff(
        y[:, None], p_v1[:, None], p_v2[:, None], ["glaucoma"], groups, n_boot=1000, seed=SEED
    )["glaucoma"]
    milestone = bool(v2["ci"][0] >= MILESTONE)
    by_device = {}
    for device in sorted(set(devices)):
        m = devices == device
        members = [g for g, keep in zip(groups, m, strict=True) if keep]
        by_device[device] = {"images": int(m.sum()), "glaucoma": int(y[m].sum())}
        if y[m].sum() >= 30:  # sinon AUROC trop imprécise pour être rapportée
            by_device[device] |= {
                "v1": auroc_ci(y[m], p_v1[m], members, seed=SEED),
                "v2": auroc_ci(y[m], p_v2[m], members, seed=SEED),
            }
    return {
        "v2": v2,
        "v1": confirm(y, p_v1, groups, threshold_v1),
        "gain_v2_minus_v1": gain,
        "by_device": by_device,
        "milestone_0_75_met": milestone,
        "goal_0_80_met": bool(v2["ci"][0] >= GOAL),
        "v2_replaces_v1": bool(milestone and gain["ci"][0] > 0),
    }


def development_sites(args: argparse.Namespace, backbone: str) -> dict[str, Site]:
    hygd = HYGDDataset(args.hygd_root)
    tables = {
        "airogs": airogs_table(args.airogs_root).assign(patient=lambda t: t["id"]),
        "odir": odir_table(args.odir_root),
        "papila": papila_table(args.papila_root),
    }
    sites = {}
    for name, table in tables.items():
        table = table[table["glaucoma"] != -1].reset_index(drop=True)  # yeux suspects exclus, comme le 27 nov.
        X = load_embeddings(args.embeddings, name, table["key"].tolist(), backbone=backbone)
        sites[name] = (X, table["glaucoma"].to_numpy().astype(int), table["patient"].astype(str).tolist())
    X = load_embeddings(args.embeddings, "hygd", hygd.image_keys, backbone=backbone)
    sites["hygd"] = (X, hygd.df["glaucoma"].to_numpy().astype(int), hygd.groups)
    return sites


def run_test(args: argparse.Namespace) -> dict:
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    backbone = selection["chosen"].split("/")[0]
    state = torch.load(HEAD_V2, map_location="cpu", weights_only=True)
    if head_sha256(state) != selection["head_sha256"]:
        raise SystemExit(f"{HEAD_V2} n'est pas la tête retenue par l'étape « selection »")
    ds = ChaksuDataset(args.chaksu_root)
    X = {b: load_embeddings(args.embeddings, "chaksu", ds.image_keys, backbone=b) for b in {backbone, "retfound"}}
    linked: set[int] = set()
    for features, _, _ in development_sites(args, "retfound").values():
        linked |= {j for _, j in cross_pairs(features, X["retfound"])}
    keep = ~np.isin(np.arange(len(ds)), sorted(linked))
    groups, pairs = independent_groups(X["retfound"][keep], [g for g, k in zip(ds.groups, keep, strict=True) if k])

    def scores(weights: dict, features: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = torch.as_tensor(features, dtype=torch.float32) @ weights["fc.weight"].T + weights["fc.bias"]
        return torch.sigmoid(logits)[:, 0].numpy()

    v1 = torch.load(HEAD_V1, map_location="cpu", weights_only=True)
    threshold_v1 = json.loads(RESULT_V1.read_text(encoding="utf-8"))["threshold"]
    y = ds.df["glaucoma"].to_numpy()[keep].astype(int)
    return {
        "chosen": selection["chosen"],
        "excluded_duplicates_with_development": len(linked),
        "near_duplicate_pairs_grouped": pairs,
        **evaluate(
            y,
            list(groups),
            ds.df["device"].to_numpy()[keep],
            scores(v1, X["retfound"][keep]),
            scores(state, X[backbone][keep]),
            threshold_v1,
            selection["threshold"],
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["selection", "test"])
    parser.add_argument("--plan-valide", required=True)
    parser.add_argument("--papila-root", type=Path, required=True)
    parser.add_argument("--airogs-root", type=Path, default=Path("data/raw/airogs_lite"))
    parser.add_argument("--odir-root", type=Path, default=Path("data/raw/odir"))
    parser.add_argument("--hygd-root", type=Path, default=Path("data/raw/hygd"))
    parser.add_argument("--chaksu-root", type=Path, default=Path("data/raw/chaksu"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()
    if date.fromisoformat(args.plan_valide) < PROPOSED:
        raise SystemExit(f"--plan-valide doit être >= {PROPOSED}")
    output = SELECTION if args.step == "selection" else RESULT
    if output.exists():
        raise SystemExit(f"{output} existe déjà : passage unique, rien n'est réécrit")
    stamp = {"plan": f"{PLAN}, validé par Marc le {args.plan_valide}, avant tout calcul", "run": run_info()}
    if args.step == "selection":
        report, head = select({b: development_sites(args, b) for b in BACKBONES})
        torch.save(head.state_dict(), HEAD_V2)
    else:
        report = run_test(args)
    output.write_text(json.dumps({**stamp, **report}, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
