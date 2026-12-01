"""Doublons entre les bases de test photos cliniques (DDI, PAD-UFES-20) et ISIC 2019.

Contrôle demandé par le tuteur le 1er décembre 2026, après les passages uniques du plan
`docs/plans/photos_cliniques.md` : la tête peau servie est apprise sur ISIC 2019 ; une image
de DDI ou de PAD-UFES-20 presque identique à une image d'ISIC 2019 aurait été vue pendant
l'apprentissage.

Deux contrôles, sur les représentations PanDerm-Large déjà en cache (même checkpoint, même
transformation, vérifiés avant comparaison) :
- empreinte de fichier identique (SHA-256 tronquée enregistrée dans les caches) ;
- quasi-doublon : cosinus >= 0,999, le seuil du projet.

Passage unique : refuse de réécrire `results/doublons_inter_bases.json`. Les résultats déjà
archivés ne sont pas recalculés ; seuls des totaux et des identifiants ISIC sont publiés.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.duplicates import NEAR_DUPLICATE_COSINE, near_duplicate_pairs  # noqa: E402
from src.eval.provenance import input_fingerprints, run_info  # noqa: E402

REFERENCE = Path("embeddings_derm/isic2019_none_224_panderm_large.npz")
TESTS = {"ddi": Path("embeddings/ddi_panderm_large.npz"), "pad_ufes20": Path("embeddings/pad_ufes20_panderm_large.npz")}
RESULT = Path("results/doublons_inter_bases.json")
COMPARED_META = ("checkpoint_sha256", "image_size", "transform")


def load(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    X = z["X"].astype(np.float32)
    if not np.isfinite(X).all() or len(set(z["keys"])) != len(z["keys"]):
        raise ValueError(f"{path} : valeurs non finies ou clés en double")
    return {
        "keys": [str(k) for k in z["keys"]],
        "X": X,
        "sha": [str(s) for s in z["source_sha256"]],
        "assumed": z["source_assumed"].astype(bool),
        "meta": json.loads(str(z["meta"])),
    }


def cross_pairs(X_test: np.ndarray, X_ref: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Paires (i dans la base de test, j dans la référence) de cosinus >= seuil."""
    pairs = near_duplicate_pairs(np.concatenate([X_test, X_ref]), threshold)
    n = len(X_test)
    return [(i, j - n) for i, j in pairs if i < n <= j]


def compare(test: dict, ref: dict, threshold: float = NEAR_DUPLICATE_COSINE) -> dict:
    ref_sha = {s: k for s, k in zip(ref["sha"], ref["keys"], strict=True)}
    same_file = sorted({ref_sha[s] for s in test["sha"] if s in ref_sha})
    pairs = cross_pairs(test["X"], ref["X"], threshold)
    return {
        "images": len(test["keys"]),
        "same_file_isic_keys": same_file,
        "near_duplicate_pairs": len(pairs),
        "test_images_linked": len({i for i, _ in pairs}),
        "near_duplicate_isic_keys": sorted({ref["keys"][j] for _, j in pairs}),
    }


def main() -> None:
    if RESULT.exists():
        raise SystemExit(f"{RESULT} existe déjà : passage unique, rien n'est réécrit")
    ref = load(REFERENCE)
    report = {
        "control": "doublons DDI / PAD-UFES-20 contre ISIC 2019, accord du tuteur du 2026-12-01",
        "near_duplicate_cosine": NEAR_DUPLICATE_COSINE,
        "reference_images": len(ref["keys"]),
        "reference_file_fingerprint_assumed": int(ref["assumed"].sum()),
        "run": run_info(),
        "inputs": input_fingerprints({"isic2019": REFERENCE, **TESTS}),
        "bases": {},
    }
    for name, path in TESTS.items():
        test = load(path)
        if any(test["meta"].get(k) != ref["meta"].get(k) for k in COMPARED_META):
            raise ValueError(f"{name} : représentations non comparables à ISIC 2019 ({COMPARED_META})")
        report["bases"][name] = compare(test, ref)
    RESULT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("run", "inputs")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
