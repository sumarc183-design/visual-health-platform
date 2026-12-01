"""Tête de classification multi-label branchée sur les features RETFound gelées."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class MultiLabelHead(nn.Module):
    def __init__(self, embedding_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)  # logits ; appliquer sigmoid pour les probabilités


def train_head(
    head: MultiLabelHead,
    train_loader: DataLoader,
    epochs: int,
    lr: float,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> MultiLabelHead:
    head.to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        head.train()
        total, count = 0.0, 0
        for embeddings, labels in train_loader:
            embeddings, labels = embeddings.to(device), labels.float().to(device)
            optimizer.zero_grad()
            loss = criterion(head(embeddings), labels)
            loss.backward()
            optimizer.step()
            total, count = total + loss.item() * len(labels), count + len(labels)
        # Moyenne sur l'epoch : la loss du dernier batch seul oscille au hasard du tirage.
        print(f"epoch {epoch + 1}/{epochs} — train loss: {total / count:.4f}")

    return head


PROBE_TOLERANCE = 1e-3


def check_finite_state_dict(state_dict: dict, name: str = "tête") -> None:
    """Poids tous finis, sinon ValueError (une tête corrompue donnerait des scores NaN)."""
    bad = [
        k for k, v in state_dict.items() if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()
    ]
    if bad:
        raise ValueError(f"{name} : poids non finis dans {bad}")


def head_probe(state_dict: dict) -> list[float]:
    """Signature d'une tête : ses logits pour un vecteur de référence fixe
    (graine 0). Deux entraînements identiques sur CPU et GPU diffèrent de
    ~1e-7 : une empreinte au bit près les déclarerait différents, la sonde
    comparée avec une tolérance (`probes_match`) non. Sert à lier un fichier
    de seuils à la tête qui a produit ses prédictions."""
    weight = state_dict["fc.weight"].double().cpu().numpy()
    bias = state_dict["fc.bias"].double().cpu().numpy()
    reference = np.random.default_rng(0).standard_normal(weight.shape[1])
    return (weight @ reference + bias).tolist()


def probes_match(a: list[float], b: list[float], tolerance: float = PROBE_TOLERANCE) -> bool:
    return len(a) == len(b) and bool(np.allclose(a, b, rtol=tolerance, atol=tolerance))


def head_sha256(state_dict: dict) -> str:
    """Identité exacte d'une tête : SHA-256 de ses poids (float32 petit-boutiste,
    noms triés), indépendant de la façon dont le fichier a été écrit. Une autre
    tête, même réentraînée à l'identique sur une autre machine, a une autre
    identité : ses seuils doivent être recalculés."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        digest.update(name.encode())
        digest.update(state_dict[name].detach().cpu().numpy().astype("<f4").tobytes())
    return digest.hexdigest()


def head_contract(head: dict) -> dict:
    """Ce qu'une tête sauvegardée suppose de la chaîne qui la précède. Une tête
    historique sans empreinte garde ces champs à None : c'est un statut déclaré,
    pas une provenance vérifiée."""
    return {
        "backbone": head.get("backbone", "retfound"),
        "checkpoint_sha256": head.get("checkpoint_sha256"),
        "preprocess": head.get("preprocess", "none"),
        "preprocess_version": head.get("preprocess_version"),
        "image_size": head["image_size"],
        "class_names": list(head["class_names"]),
        # Constat F3 (audit du 20 nov. 2026) : type d'image et transformation peau.
        "modality": head.get("modality") or "fundus",
        "transform": head.get("transform"),
    }


# Champs ajoutés au contrat le 23 nov. 2026 : absents des fichiers de seuils antérieurs.
LATER_CONTRACT_FIELDS = ("modality", "transform")


def contracts_match(stored: dict | None, current: dict) -> bool:
    """Contrat enregistré avec des seuils == contrat de la tête chargée. Un fichier antérieur
    au 23 nov. 2026 n'a ni `modality` ni `transform` : ces deux champs ne sont alors pas
    comparés, et la tête doit avoir passé `check_head_pipeline` (contrôle contre le code)."""
    if stored is None:
        return False
    compared = {k: v for k, v in current.items() if k not in LATER_CONTRACT_FIELDS or k in stored}
    return stored == compared


def fit_head(X_train: np.ndarray, y_train: np.ndarray, seed: int = 42) -> MultiLabelHead:
    """Sonde linéaire standard du projet : 30 epochs, lr 1e-3, lots de 16, graine 42, CPU.

    Déplacée de `scripts/robustness_checks.py` le 23 nov. 2026, sans changement de calcul."""
    torch.manual_seed(seed)
    loader = DataLoader(
        list(
            zip(
                # Copie seulement si le tableau est en lecture seule (cache mappé) : mêmes valeurs,
                # sans l'avertissement de PyTorch relevé par l'audit du 1er déc.
                torch.from_numpy(np.require(X_train, requirements="W")),
                torch.from_numpy(np.require(y_train, requirements="W")),
                strict=True,
            )
        ),
        batch_size=16,
        shuffle=True,
    )
    return train_head(MultiLabelHead(X_train.shape[1], y_train.shape[1]), loader, epochs=30, lr=1e-3, device="cpu")


def head_scores(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, seed: int = 42) -> np.ndarray:
    """Probabilités de la sonde standard (`fit_head`) apprise sur (X_train, y_train), sur X_eval."""
    head = fit_head(X_train, y_train, seed)
    with torch.no_grad():
        return torch.sigmoid(head(torch.from_numpy(X_eval))).numpy()


def sigmoid_scores(head: nn.Module, X: np.ndarray) -> np.ndarray:
    """Probabilités d'une tête sur des embeddings, refusées si une valeur n'est pas finie.

    Réunit les copies de `scores` des scripts PanDerm (23 nov. 2026), sans changement de calcul."""
    from src.eval.predictions import require_finite

    with torch.no_grad():
        return require_finite(torch.sigmoid(head(torch.from_numpy(X))).numpy(), "scores")


def quiet_scores(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
    """Scores de la première classe de la sonde standard, en float32 et sans l'affichage de la
    perte à chaque epoch.

    Réunit les copies identiques de `aptos_device_check.py` et `site_adaptation.py`
    (23 nov. 2026), sans changement de calcul."""
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        return head_scores(X_train.astype(np.float32), y_train.astype(np.float32), X_eval.astype(np.float32))[:, 0]
