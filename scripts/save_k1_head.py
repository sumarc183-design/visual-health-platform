#!/usr/bin/env python3
"""Enregistre K1 (réseau classique ConvNeXt-Tiny) comme tête servie du dépistage, avec ses seuils (CPU).

Proposition de la réponse du 23 décembre 2026 (`docs/REPONSE_DEMANDES_23_DEC.md`, décision 1) :
servir K1 à la place de V, avec un seuil vérifié sur chaque site. Aucune nouvelle mesure ici :
- le corps de K1 (`third_party/k1/k1_convnext_tiny.pt`, hors dépôt) doit être exactement le K1 mesuré
  du 20 au 24 décembre (empreinte `K1_FINGERPRINT`) ;
- sa dernière couche devient `heads/dr_screening_k1_head.pt` ; corps puis tête doivent redonner la
  sortie de K1 (écart ≤ 1e-5 sur des images tirées au hasard) ;
- le seuil « sensibilité » est celui des mesures : sensibilité 0,90 sur la validation EyePACS de K1
  (998 images, coupe de la tête servie), le même que `scripts/k1_depistage.py`.

    python scripts/save_k1_head.py --checkpoint third_party/k1/k1_convnext_tiny.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.green_analysis import external_labels  # noqa: E402
from scripts.green_etape1 import K1_FINGERPRINT  # noqa: E402
from scripts.k1_depistage import K1_VALIDATION, TARGET, k1_threshold  # noqa: E402
from scripts.modele_classique import Classic, check_split, eyepacs_split  # noqa: E402
from src.eval.decision import decision_metrics  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.models.classifier_head import MultiLabelHead, head_contract, head_probe, head_sha256  # noqa: E402
from src.models.convnext_backbone import K1_ARCHITECTURE, K1_IMAGE_SIZE, ConvNeXtBackbone, load_k1_artifact  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

TOLERANCE = 1e-5


def head_payload(checkpoint: Path) -> dict:
    """Dernière couche de K1, au format des têtes servies."""
    artifact = load_k1_artifact(checkpoint)
    state = {
        "fc.weight": artifact["state_dict"]["net.head.fc.weight"].clone(),
        "fc.bias": artifact["state_dict"]["net.head.fc.bias"].clone(),
    }
    return {
        "state_dict": state,
        "class_names": ["DR"],
        "dataset": "rfmid+eyepacs",
        "modality": "fundus",
        "backbone": "convnext",
        "architecture": K1_ARCHITECTURE,
        "image_size": K1_IMAGE_SIZE,
        "preprocess": artifact["preprocess"],
        "preprocess_version": artifact["preprocess_version"],
        "checkpoint_sha256": file_fingerprint(checkpoint),
        "source": "scripts/modele_classique.py (K1, plan docs/plans/valeur_ajoutee.md), dernière couche",
        "seed": 42,
        "git_commit": run_info()["git_commit"],
    }


@torch.inference_mode()
def split_gap(checkpoint: Path, payload: dict, n: int = 4, seed: int = 42) -> float:
    """Écart maximal entre K1 entier et corps + tête, sur des images aléatoires dans [0, 1]."""
    whole = Classic()
    whole.load_state_dict(load_k1_artifact(checkpoint)["state_dict"])
    whole.eval()
    body = ConvNeXtBackbone(checkpoint)
    head = MultiLabelHead(body.embedding_dim, 1)
    head.load_state_dict(payload["state_dict"])
    head.eval()
    x = torch.rand(n, 3, K1_IMAGE_SIZE, K1_IMAGE_SIZE, generator=torch.Generator().manual_seed(seed))
    split = head(body((x - body.input_mean.reshape(1, 3, 1, 1)) / body.input_std.reshape(1, 3, 1, 1)))
    return float((torch.sigmoid(whole(x)) - torch.sigmoid(split)).abs().max())


def thresholds_report(payload: dict, embeddings: Path) -> dict:
    """Seuil « sensibilité » de K1 sur sa validation EyePACS, lié à la tête."""
    eye = external_labels(embeddings, "eyepacs")
    y = (eye["diagnosis"].to_numpy() >= 1).astype(int)
    _, held = eyepacs_split(y.astype(np.float32), list(eye["group"]))
    check_split(held)
    with np.load(K1_VALIDATION) as validation:
        if list(validation["keys"]) != list(eye["key"].iloc[held]):
            raise SystemExit("K1 et la tête servie n'ont pas la même coupe d'EyePACS")
        p = validation["p"].astype(np.float64)
    threshold = k1_threshold(embeddings)
    return {
        "dataset": "rfmid+eyepacs",
        "head_file": "dr_screening_k1_head.pt",
        "head_sha256": head_sha256(payload["state_dict"]),
        "head_contract": head_contract(payload),
        "head_probe": head_probe(payload["state_dict"]),
        "run": run_info(),
        "target_sensitivity": TARGET,
        "threshold_from": f"validation EyePACS de K1 ({len(held)} images, coupée par patient)",
        "source": "scripts/save_k1_head.py ; seuil identique à scripts/k1_depistage.py (« seuils A »)",
        "served_policy": "sensitivity",
        "classes": {
            "DR": {
                "insufficient_evidence": False,
                "threshold_sensitivity": decision_metrics(y[held], p, threshold),
                "threshold_f1": None,
            }
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=Path("third_party/k1/k1_convnext_tiny.pt"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--out", type=Path, default=Path("heads/dr_screening_k1_head.pt"))
    parser.add_argument("--thresholds-out", type=Path, default=Path("results/decision_dr_screening_k1.json"))
    args = parser.parse_args()

    if file_fingerprint(args.checkpoint) != K1_FINGERPRINT:
        raise SystemExit(f"{args.checkpoint} n'est pas le K1 mesuré ({K1_FINGERPRINT})")
    payload = head_payload(args.checkpoint)
    gap = split_gap(args.checkpoint, payload)
    if gap > TOLERANCE:
        raise SystemExit(f"corps + tête ne redonnent pas K1 (écart {gap:.1e})")
    report = thresholds_report(payload, args.embeddings)
    report["split_check_max_abs_diff"] = gap
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    text = json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    args.thresholds_out.write_text(text, encoding="utf-8", newline="\n")  # même empreinte sous Windows et Linux
    m = report["classes"]["DR"]["threshold_sensitivity"]
    print(f"Tête K1 (écart corps + tête {gap:.1e}) -> {args.out}")
    print(f"  seuil {m['threshold']:.4f} sens. {m['sensitivity']:.3f} spéc. {m['specificity']:.3f}")
    print(f"  -> {args.thresholds_out}")


if __name__ == "__main__":
    main()
