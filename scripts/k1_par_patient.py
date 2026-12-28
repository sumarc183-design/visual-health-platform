#!/usr/bin/env python3
"""Plan `docs/plans/k1_par_patient.md` : la règle B de la décision par patient, avec K1 (CPU, minutes).

Même règle, mêmes bases et mêmes critères que pour le dépistage précédent
(`scripts/dr_screening_patient.py`, plan `docs/plans/depistage_par_patient.md`) ; seuls les scores
changent : ceux de K1, déjà calculés (étape 1 de G, 23 déc.), et sa validation EyePACS.
- Seuil A : le seuil par image servi de K1 (`results/decision_dr_screening_k1.json`).
- Seuil B : moyenne des images de chaque œil, maximum des deux yeux, seuil choisi au niveau patient
  sur la validation EyePACS de K1 (sensibilité 0,90), jamais réglé sur DeepDRiD ni Messidor-2.
- Critères sur DeepDRiD (500 patients) : spécificité B − A, borne basse > 0 ; sensibilité de B,
  borne basse ≥ 0,80. Messidor-2 en confirmation, sans critère. Totaux seulement.

    python scripts/k1_par_patient.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dr_screening_patient import (  # noqa: E402
    CRITERION_SENSITIVITY,
    N_BOOT,
    SEED,
    evaluate,
    eye_table,
    patient_table,
)
from scripts.green_analysis import external_labels  # noqa: E402
from scripts.green_etape1 import K1_FINGERPRINT, WORK  # noqa: E402
from scripts.k1_depistage import K1_VALIDATION, TARGET  # noqa: E402
from scripts.modele_classique import check_split, eyepacs_split  # noqa: E402
from src.eval.decision import choose_threshold, decision_metrics  # noqa: E402
from src.eval.provenance import run_info  # noqa: E402
from src.eval.single_run import single_run  # noqa: E402
from src.models.classifier_head import head_sha256  # noqa: E402
from src.models.embedding_cache import file_fingerprint  # noqa: E402

PLAN = "docs/plans/k1_par_patient.md"
DEEPDRID, MESSIDOR = Path("results/confirmation_deepdrid.npz"), Path("results/confirmation_messidor2.npz")
K1_HEAD, K1_THRESHOLDS = Path("heads/dr_screening_k1_head.pt"), Path("results/decision_dr_screening_k1.json")


def k1_scores(name: str, keys: np.ndarray) -> np.ndarray:
    """Scores de K1 déjà calculés pour la base, dans l'ordre des clés de la confirmation."""
    with np.load(WORK / f"k1_{name}.npz", allow_pickle=False) as f:
        if str(f["fingerprint"]) != K1_FINGERPRINT or f["keys"].tolist() != keys.tolist():
            raise SystemExit(f"{name} : scores de K1 d'un autre modèle ou d'autres images")
        return f["p"].astype(np.float64)


def deepdrid_patients(good_quality_only: bool = False):
    with np.load(DEEPDRID, allow_pickle=False) as d:
        keys, groups, grade, good = d["keys"], d["groups"], d["grade"], d["good_quality"]
    p = k1_scores("deepdrid", keys)
    keep = good if good_quality_only else np.ones(len(keys), bool)
    eye = np.array([k.rsplit("/", 1)[1].split("_")[1][0] for k in keys])  # comme dr_screening_patient.py
    if not set(eye) <= {"l", "r"}:
        raise SystemExit("œil DeepDRiD illisible dans les clés")
    return patient_table(eye_table(groups[keep], eye[keep], p[keep], grade[keep]))


def messidor_patients():
    with np.load(MESSIDOR, allow_pickle=False) as d:
        keys, groups, grade = d["keys"], d["groups"], d["grade"]
    eyes = eye_table(groups, keys, k1_scores("messidor2", keys), grade)
    if (eyes["n_images"] != 1).any():
        raise SystemExit("Messidor-2 : plus d'une image par œil")
    return patient_table(eyes)


def eyepacs_threshold(embeddings: Path, threshold_a: float) -> tuple[float, dict]:
    """Seuil B de K1, au niveau patient, sur sa validation EyePACS (coupe de la tête servie)."""
    eye = external_labels(embeddings, "eyepacs")
    y = (eye["diagnosis"].to_numpy() >= 1).astype(int)
    _, held = eyepacs_split(y.astype(np.float32), list(eye["group"]))
    check_split(held)
    with np.load(K1_VALIDATION) as validation:
        if list(validation["keys"]) != list(eye["key"].iloc[held]):
            raise SystemExit("K1 et la tête servie n'ont pas la même coupe d'EyePACS")
        p = validation["p"].astype(np.float64)
    if abs(choose_threshold(y[held], p, "sensitivity", TARGET) - threshold_a) > 1e-9:
        raise SystemExit("la validation EyePACS ne redonne pas le seuil par image servi de K1")
    side = eye["key"].iloc[held].str.rsplit("_", n=1).str[1].to_numpy()
    patients = patient_table(
        eye_table(eye["group"].iloc[held].astype(str).to_numpy(), side, p, eye["diagnosis"].iloc[held].to_numpy())
    )
    y_pat = (patients["grade"].to_numpy() >= 1).astype(int)
    threshold_b = choose_threshold(y_pat, patients["score_mean"].to_numpy(), "sensitivity", TARGET)
    return threshold_b, {
        "n_images": int(len(held)),
        "n_patients": int(len(patients)),
        "n_positive_patients": int(y_pat.sum()),
        "patient_metrics_at_threshold_B": decision_metrics(y_pat, patients["score_mean"].to_numpy(), threshold_b),
    }


def served_identity() -> dict:
    """Tête et seuils de K1 (`scripts/save_k1_head.py`) : `load_patient_rule` n'accepte ce résultat que pour eux."""
    import torch

    head = torch.load(K1_HEAD, map_location="cpu", weights_only=True)
    if head.get("backbone") != "convnext" or head.get("checkpoint_sha256") != K1_FINGERPRINT:
        raise SystemExit(f"{K1_HEAD} n'est pas la tête du K1 mesuré")
    return {
        "head_file": K1_HEAD.name,
        "head_sha256": head_sha256(head["state_dict"]),
        "checkpoint_sha256": head["checkpoint_sha256"],
        "thresholds_file": K1_THRESHOLDS.name,
        "thresholds_fingerprint": file_fingerprint(K1_THRESHOLDS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    parser.add_argument("--out", type=Path, default=Path("results/dr_screening_patient_k1.json"))
    args = parser.parse_args()

    identity = served_identity()
    thresholds = json.loads(K1_THRESHOLDS.read_text(encoding="utf-8"))
    threshold_a = thresholds["classes"]["DR"]["threshold_sensitivity"]["threshold"]
    threshold_b, eyepacs = eyepacs_threshold(args.embeddings, threshold_a)
    deepdrid, messidor = deepdrid_patients(), messidor_patients()  # entrées contrôlées avant la réservation

    with single_run(args.out) as save:
        main_report = evaluate(deepdrid, threshold_a, threshold_b, with_bootstrap=True)
        ci = main_report["ci95"]
        criteria = {
            "specificity_gain": {
                "value": main_report["spec_diff_B_minus_A"],
                "ci95": ci["spec_diff_B_minus_A"],
                "rule": "borne basse > 0",
                "met": bool(ci["spec_diff_B_minus_A"][0] > 0),
            },
            "sensitivity_B": {
                "value": main_report["rules"]["B"]["sensitivity"],
                "ci95": ci["sens_B"],
                "rule": f"borne basse >= {CRITERION_SENSITIVITY}",
                "met": bool(ci["sens_B"][0] >= CRITERION_SENSITIVITY),
            },
        }
        report = {
            "plan": PLAN,
            "run": run_info(),
            "served_head": identity,
            "threshold_A_image": threshold_a,
            "threshold_B_patient": threshold_b,
            "target_sensitivity": TARGET,
            "bootstrap": {"unit": "patient", "n_boot": N_BOOT, "seed": SEED, "paired": True},
            "eyepacs_validation": eyepacs,
            "deepdrid": main_report,
            "criteria": criteria,
            "criteria_met": all(c["met"] for c in criteria.values()),
            "deepdrid_good_quality_only": evaluate(
                deepdrid_patients(good_quality_only=True), threshold_a, threshold_b, with_bootstrap=False
            ),
            "messidor2": evaluate(messidor, threshold_a, threshold_b, with_bootstrap=True),
        }
        save(report)

    print(f"seuil A (image) {threshold_a:.4f} ; seuil B (patient, EyePACS) {threshold_b:.4f}")
    for name, c in criteria.items():
        print(f"critère {name} : {c['value']:.3f} IC {c['ci95'][0]:.3f} ; {c['ci95'][1]:.3f} -> {c['met']}")
    print("critères atteints" if report["criteria_met"] else "critères non atteints")


if __name__ == "__main__":
    main()
