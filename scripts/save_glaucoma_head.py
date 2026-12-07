#!/usr/bin/env python3
"""Met la tête glaucome du 27 novembre 2026 au format servi par `predict.py --glaucoma`.

La tête (`results/glaucoma_head.pt`, linéaire sur RETFound, apprise sur AIROGS ; plan
`docs/plans/glaucome.md`) n'est ni réentraînée ni modifiée : ses poids sont recopiés tels quels
dans le format des têtes servies, avec son contrat (modèle, prétraitement, taille, empreinte
du checkpoint) et son seuil (sensibilité 0,90 sur la validation AIROGS). Démonstration locale :
la tête et ses seuils restent hors du dépôt tant que la clause « pas de modification »
d'AIROGS n'est pas tranchée (`.gitignore`).

Contrôles avant écriture : empreinte de la tête et du checkpoint conformes au contrat local ;
après écriture, `Predictor` redonne, image par image, le score de la mesure (embeddings du
cache ODIR) sur 20 images d'ODIR.

    python scripts/save_glaucoma_head.py --odir-images "data/raw/odir/ODIR-5K/ODIR-5K/Training Images"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.fundus_preprocess import PREPROCESS_VERSION  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.classifier_head import head_contract, head_sha256  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.registry import REGISTRY, RETFOUND_CHECKPOINT  # noqa: E402

SOURCE = Path("results/glaucoma_head.pt")
CONTRACT = Path("results/glaucoma_head_contract.json")
RESULT = Path("results/glaucoma_head.json")
ODIR_CACHE = Path("embeddings/odir_crop-mask_224_RETFound_mae_natureCFP.npz")
CLASS = "glaucoma"
# Tolérance des contrôles qui repartent de l'image (panderm_snapshot, check_quality_warning) :
# le cache ODIR a été calculé sur un autre poste ; écart observé le 7 déc. : 1,2e-5.
N_CHECK, TOLERANCE = 20, 1e-4


def artifact(state_dict: dict, contract: dict) -> dict:
    return {
        "state_dict": state_dict,
        "class_names": [CLASS],
        "dataset": "airogs",
        "modality": "fundus",
        "backbone": "retfound",
        "image_size": contract["image_size"],
        "preprocess": contract["preprocess"],
        "preprocess_version": contract["preprocess_version"],
        "checkpoint_sha256": contract["checkpoint_sha256"],
        "source_head": f"{SOURCE} (head_sha256 {contract['head_sha256']}), plan {contract['plan']}",
    }


def thresholds_report(head: dict, contract: dict, result: dict, head_file: str) -> dict:
    main = result["odir"]["main"]
    return {
        "dataset": "airogs",
        "head_file": head_file,
        "head_sha256": head_sha256(head["state_dict"]),
        "head_contract": head_contract(head),
        "run": run_info(),
        "target_sensitivity": 0.90,
        "threshold_from": contract["threshold_policy"],
        "source": f"{RESULT} (passage unique du 27 nov. 2026), sans recalcul",
        "classes": {
            CLASS: {
                "insufficient_evidence": False,
                "threshold_sensitivity": {"threshold": contract["threshold"]},
                "threshold_f1": None,
                "odir_external": {k: main[k] for k in ("auroc", "sensitivity", "specificity")},
                "limit": contract["threshold_limit"],
            }
        },
    }


def check_against_cache(head_path: Path, thresholds_path: Path, images: Path) -> float:
    """Écart maximal entre le score servi (image -> Predictor) et le score de la mesure (cache)."""
    from src.pipeline.inference import Predictor

    z = np.load(ODIR_CACHE, allow_pickle=False)
    keys, X = [str(k) for k in z["keys"][:N_CHECK]], z["X"][:N_CHECK]
    state = torch.load(SOURCE, map_location="cpu", weights_only=True)
    w, b = state["fc.weight"].double().numpy(), state["fc.bias"].double().numpy()
    measured = 1 / (1 + np.exp(-(X.astype(np.float64) @ w.T + b)))[:, 0]
    predictor = Predictor(head_path, RETFOUND_CHECKPOINT, thresholds_path, policy="sensitivity", trust_checkpoint=True)
    served = np.array([float(predictor.probabilities(images / k)[0]) for k in keys])
    return float(np.abs(served - measured).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--odir-images", type=Path, required=True)
    args = parser.parse_args()
    entry = REGISTRY["glaucoma"]
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    state = torch.load(SOURCE, map_location="cpu", weights_only=True)
    if file_fingerprint(SOURCE) != contract["head_sha256"]:  # empreinte du fichier (contrat du 27 nov.)
        raise SystemExit(f"{SOURCE} n'est pas la tête du contrat local")
    if file_fingerprint(RETFOUND_CHECKPOINT) != contract["checkpoint_sha256"]:
        raise SystemExit("checkpoint RETFound différent de celui de la mesure")
    if contract["preprocess_version"] != PREPROCESS_VERSION:
        raise SystemExit("version de prétraitement différente de celle de la mesure")
    head = artifact(state, contract)
    entry.head.parent.mkdir(parents=True, exist_ok=True)
    torch.save(head, entry.head)
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    report = thresholds_report(head, contract, result, entry.head.name)
    entry.thresholds.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    gap = check_against_cache(entry.head, entry.thresholds, args.odir_images)
    print(f"{entry.head} et {entry.thresholds} écrits ; écart au score de la mesure sur {N_CHECK} images : {gap:.1e}")
    if gap > TOLERANCE:
        entry.head.unlink()
        entry.thresholds.unlink()
        raise SystemExit(f"écart {gap:.1e} > {TOLERANCE:.0e} : fichiers retirés")


if __name__ == "__main__":
    main()
