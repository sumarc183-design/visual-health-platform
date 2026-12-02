#!/usr/bin/env python3
"""Contrôle de bout en bout du socle sur bases externes : `predict.py` redonne-t-il les scores archivés ?

Plan : `docs/plans/socle_modulaire.md`, validé par le tuteur le 26 novembre 2026 (critère 5).
Passage unique, rien n'est réglé après lecture.

Pour chaque tête servie, 20 images tirées avec la graine 42 dans une base externe déjà
archivée : rétine (`--dr-screening`) sur Messidor-2 (`results/confirmation_messidor2.npz`,
`p_dr_screening`) ; peau (`--skin`) sur MILK10k (`results/panderm_snapshot_milk10k.npz`,
`scores_P`, 8 classes). Les images passent par `predict.py` lui-même (préréglage servi,
options par défaut, un appel par tête), et chaque score est comparé au score archivé.

Critère : écart maximal <= 1e-5 et même décision (score >= seuil) pour les 40 images.

Sortie : `results/socle_check.json` (totaux et empreintes, aucune image ni aucun score par image).

Exemple :
    python scripts/socle_check.py --messidor-root data/raw/messidor2 --milk-root data/raw/milk10k
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.provenance import run_info  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/socle_modulaire.md (validé par le tuteur le 26 nov. 2026)"
SEED = 42
N_IMAGES = 20
TOLERANCE = 1e-5
SKIN_CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def sample(n_total: int, n: int = N_IMAGES, seed: int = SEED) -> np.ndarray:
    """Indices tirés sans remise, dans l'ordre du tirage."""
    return np.random.default_rng(seed).choice(n_total, size=n, replace=False)


def compare(archived: np.ndarray, predictions: list[dict], classes: list[str]) -> dict:
    """`archived[i, c]` contre `predictions[i]["findings"][classes[c]]` (score et décision)."""
    if len(predictions) != len(archived):
        raise ValueError("autant de prédictions que d'images attendues")
    gaps, disagreements, rejected = [], 0, 0
    for row, pred in zip(archived, predictions, strict=True):
        if pred.get("rejected"):
            rejected += 1
            continue
        for c, name in enumerate(classes):
            finding = pred["findings"][name]
            gaps.append(abs(finding["probability"] - float(row[c])))
            if finding["threshold"] is not None:
                archived_positive = float(row[c]) >= finding["threshold"]
                disagreements += archived_positive != (finding["decision"] == "positif")
    max_gap = max(gaps) if gaps else float("nan")
    return {
        "images": len(predictions),
        "rejected": rejected,
        "scores_compared": len(gaps),
        "max_abs_gap": max_gap,
        "decision_disagreements": int(disagreements),
        "met": bool(rejected == 0 and gaps and max_gap <= TOLERANCE and disagreements == 0),
    }


def run_predict(images: list[Path], preset: str, out: Path) -> list[dict]:
    options = preset.split()
    cmd = [sys.executable, "-X", "utf8", str(ROOT / "predict.py"), *map(str, images), *options, "--out", str(out)]
    done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if done.returncode != 0:
        raise RuntimeError(f"predict.py {preset} a échoué :\n{done.stderr[-2000:]}")
    return json.loads(out.read_text(encoding="utf-8"))["predictions"]


def by_name(root: Path, suffixes: tuple[str, ...]) -> dict[str, Path]:
    files = [p for p in root.rglob("*") if p.suffix.lower() in suffixes]
    paths = {p.name.lower(): p for p in files}
    if len(paths) != len(files):
        raise ValueError(f"noms d'images en double sous {root}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--messidor-root", type=Path, required=True)
    parser.add_argument("--milk-root", type=Path, required=True)
    parser.add_argument("--messidor-snapshot", type=Path, default=Path("results/confirmation_messidor2.npz"))
    parser.add_argument("--milk-snapshot", type=Path, default=Path("results/panderm_snapshot_milk10k.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/socle_check.json"))
    args = parser.parse_args()

    report = {"plan": PLAN, "run": run_info(), "seed": SEED, "tolerance": TOLERANCE, "heads": {}}
    with tempfile.TemporaryDirectory() as tmp:
        d = np.load(args.messidor_snapshot)
        idx = sample(len(d["keys"]))
        files = by_name(args.messidor_root, (".png", ".jpg", ".jpeg", ".tif"))
        images = [files[k.split("/", 1)[1].lower()] for k in d["keys"][idx]]
        preds = run_predict(images, "--dr-screening", Path(tmp) / "dr.json")
        report["heads"]["dr_screening"] = {
            "base": "Messidor-2",
            "snapshot": str(args.messidor_snapshot),
            "snapshot_sha256": file_fingerprint(args.messidor_snapshot),
        } | compare(d["p_dr_screening"][idx, None], preds, ["DR"])

        m = np.load(args.milk_snapshot)
        idx = sample(len(m["keys"]))
        files = by_name(args.milk_root / "images", (".jpg", ".jpeg", ".png"))
        images = [files[k.split("/", 1)[1].lower() + ".jpg"] for k in m["keys"][idx]]
        preds = run_predict(images, "--skin --dermoscopie", Path(tmp) / "skin.json")
        report["heads"]["skin"] = {
            "base": "MILK10k (dermoscopie)",
            "snapshot": str(args.milk_snapshot),
            "snapshot_sha256": file_fingerprint(args.milk_snapshot),
        } | compare(m["scores_P"][idx], preds, SKIN_CLASSES)

    report["criterion_met"] = all(h["met"] for h in report["heads"].values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, h in report["heads"].items():
        print(
            f"{name:13s} {h['base']} : {h['images']} images, {h['scores_compared']} scores, écart max "
            f"{h['max_abs_gap']:.2e}, décisions différentes {h['decision_disagreements']}, refusées {h['rejected']}"
            f" -> {h['met']}"
        )
    print("critère atteint" if report["criterion_met"] else "critère non atteint")


if __name__ == "__main__":
    main()
