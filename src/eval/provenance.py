"""État du code et versions d'un run, à enregistrer dans ses résultats."""

from __future__ import annotations

import hashlib
import math
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

PACKAGES = ("numpy", "scikit-learn", "torch", "timm")


def git_commit() -> str | None:
    """Commit du code exécuté (+ « -dirty » si des fichiers suivis sont modifiés)."""
    repo = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ("-dirty" if dirty else "")


def json_safe(obj):
    """Remplace récursivement les flottants non finis par None (JSON strict, constat N4 du 23 nov.).

    None veut dire « indéfini » (dénominateur nul, aucun tirage valide), jamais « zéro ».
    """
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def run_info() -> dict:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {"git_commit": git_commit(), "python": platform.python_version(), "versions": versions}


def data_fingerprint(obj) -> str:
    """Empreinte SHA-256 (16 premiers caractères) d'une entrée de calcul (constat de l'audit du 1er déc.).

    Accepte un fichier (Path), un tableau NumPy (forme, type et valeurs) ou un DataFrame
    (contenu CSV, sans index), pour lier un rapport aux entrées réellement utilisées.
    """
    digest = hashlib.sha256()
    if isinstance(obj, Path):
        with open(obj, "rb") as f:
            while chunk := f.read(1 << 24):
                digest.update(chunk)
    elif isinstance(obj, np.ndarray):
        digest.update(f"{obj.shape}|{obj.dtype}|".encode())
        digest.update(np.ascontiguousarray(obj).tobytes())
    elif hasattr(obj, "to_csv"):
        digest.update(obj.to_csv(index=False).encode("utf-8"))
    else:
        raise TypeError(f"type d'entrée non pris en charge : {type(obj).__name__}")
    return digest.hexdigest()[:16]


def input_fingerprints(inputs: dict) -> dict[str, str]:
    """Empreintes de chaque entrée nommée, à enregistrer dans le rapport d'un passage."""
    return {name: data_fingerprint(value) for name, value in sorted(inputs.items())}


def check_inputs_unchanged(recorded: dict | None, current: dict[str, str]) -> None:
    """Refuse de poursuivre si les entrées diffèrent de celles d'une étape précédente."""
    if not recorded:
        raise ValueError("empreintes des entrées absentes de l'étape précédente : rien n'est relié")
    changed = sorted(k for k in recorded.keys() | current.keys() if recorded.get(k) != current.get(k))
    if changed:
        raise ValueError(f"entrées modifiées depuis l'étape précédente : {', '.join(changed)}")
