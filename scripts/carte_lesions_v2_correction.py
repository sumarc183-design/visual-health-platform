"""Correction du descriptif « plancher + tête » du test de la carte de lésions v2 (DeepDRiD).

Le script du test (`scripts/carte_lesions_v2.py`) comptait la tête de dépistage positive sur
toutes les images : `any(decision)` sur les textes « positif »/« négatif », toujours vrai. Ce
script recalcule ce seul descriptif, sans rien réécrire :

- cases colorées par image : `embeddings/deepdrid_lesion_cells_v2.npz` (`v2_cells_ge_floor`) ;
- décision de la tête servie : probabilités `p_dr_screening` de
  `results/confirmation_deepdrid.npz` (passage du 30 novembre), seuil de la politique servie
  (`sensitivity`), après vérification que la tête, le checkpoint et le fichier de seuils sont
  ceux servis aujourd'hui (empreintes de la tête, du checkpoint et des seuils) ;
- grades : ceux de `confirmation_deepdrid.npz`, contrôlés contre les effectifs du test.

Plan : `docs/plans/carte_lesions_v2.md`, section « Correction du descriptif ». Sortie :
`results/carte_lesions_v2_correction.json`, jamais réécrit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.provenance import run_info  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402
from src.pipeline.registry import REGISTRY  # noqa: E402
from src.pipeline.served_head import load_served_head  # noqa: E402

CELLS = Path("embeddings/deepdrid_lesion_cells_v2.npz")
SCREENING = Path("results/confirmation_deepdrid.npz")
SCREENING_REPORT = Path("results/confirmation_deepdrid.json")
TEST = Path("results/carte_lesions_v2_test.json")
RESULT = Path("results/carte_lesions_v2_correction.json")


def served_identity() -> tuple[dict, float]:
    """Identité et seuil de la tête de dépistage servie aujourd'hui."""
    preset = REGISTRY["dr_screening"].preset()
    served = load_served_head(preset["head"], file_fingerprint(preset["checkpoint"]), preset["thresholds"])
    policy = f"threshold_{preset['policy']}"
    return served.identity, float(served.thresholds["classes"]["DR"][policy]["threshold"])


def display_shares(coloured: np.ndarray, head_positive: np.ndarray, grade: np.ndarray) -> dict:
    out = {}
    for g, mask in (("grade0", grade == 0), ("grade1", grade == 1), ("grade_ge2", grade >= 2)):
        out[g] = {
            "images": int(mask.sum()),
            "head_positive_share": float(head_positive[mask].mean()),
            "share_with_coloured_cells_floor_only": float(coloured[mask].mean()),
            "share_with_coloured_cells_floor_and_head": float((coloured & head_positive)[mask].mean()),
        }
    return out


def main() -> None:
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : jamais réécrit")
    identity, threshold = served_identity()
    stored = json.loads(SCREENING_REPORT.read_text(encoding="utf-8"))
    same = ("head_sha256", "checkpoint_sha256", "thresholds_fingerprint")
    if any(stored["dr_screening_identity"][k] != identity[k] for k in same):
        raise SystemExit("la tête servie a changé depuis confirmation_deepdrid : recalcul nécessaire")
    if abs(stored["dr_screening_threshold"] - threshold) > 1e-12:
        raise SystemExit("seuil servi différent de celui de confirmation_deepdrid")
    with np.load(CELLS, allow_pickle=False) as z:
        ids, cells = [str(i) for i in z["ids"]], z["v2_cells_ge_floor"]
    with np.load(SCREENING, allow_pickle=False) as z:
        keys, grade, p = [str(k) for k in z["keys"]], z["grade"], z["p_dr_screening"].astype(np.float64)
    if ids != keys:
        raise SystemExit("identifiants DeepDRiD non alignés")
    test = json.loads(TEST.read_text(encoding="utf-8"))
    for g, mask in (("grade0", grade == 0), ("grade1", grade == 1), ("grade_ge2", grade >= 2)):
        if int(mask.sum()) != test["display_deepdrid"][g]["images"]:
            raise SystemExit(f"effectif {g} différent de celui du test")
    coloured, head_positive = cells > 0, p >= threshold
    report = {
        "plan": "docs/plans/carte_lesions_v2.md (Correction du descriptif)",
        "run": run_info(),
        "inputs": {str(f): file_fingerprint(f) for f in (CELLS, SCREENING, TEST)},
        "dr_screening_identity": identity,
        "threshold": threshold,
        "display_deepdrid": display_shares(coloured, head_positive, grade),
    }
    RESULT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["display_deepdrid"], indent=2))


if __name__ == "__main__":
    main()
