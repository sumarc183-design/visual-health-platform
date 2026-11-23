"""Cache des embeddings RETFound, un fichier .npz par configuration.

Le backbone est figé : l'embedding d'une image ne dépend que de l'image, de
son prétraitement, de la taille et du checkpoint. Le recalculer à chaque run
coûtait ~10 min de GPU pour n'entraîner qu'une tête linéaire. Avec le cache
(sur Google Drive dans Colab), les expériences sur la tête tournent en
quelques secondes, sur CPU, et le backbone n'est même pas chargé.

Indexé par image (`dataset.image_keys`), pas par split : changer de split ou
d'étiquettes réutilise les embeddings déjà calculés.

Le nom du fichier ne suffit pas à garantir que les embeddings sont à jour :
un checkpoint remplacé sous le même nom, ou un prétraitement modifié, les
rendrait périmés sans erreur. Le cache enregistre donc une empreinte de sa
configuration (`meta` : empreinte du contenu du checkpoint, prétraitement et
sa version, taille d'image) et refuse de servir des embeddings calculés avec
une autre. Un ancien cache sans empreinte est adopté une fois, avec un
avertissement.

Contenu des images source (constat 6 de l'audit du 15 novembre) : chaque
embedding peut porter l'empreinte (`file_fingerprint`) du fichier image dont il
vient (`add(..., sources=...)`). `check_sources` compare ces empreintes aux
fichiers présents et refuse le cache si une image a changé sous la même clé.
Une empreinte posée après coup sur un embedding plus ancien (`adopt=True`) est
une déclaration, pas une preuve : elle est marquée « supposée » image par image
et ne sert qu'à détecter les changements suivants.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ASSUMED_KEY = "assumed_not_verified"


class CacheMismatchError(RuntimeError):
    """Le cache a été calculé avec une autre configuration que celle demandée."""


def file_fingerprint(path: str | Path, chunk_size: int = 1 << 24) -> str:
    """Empreinte SHA-256 (16 premiers caractères) du contenu d'un fichier."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()[:16]


class EmbeddingCache:
    def __init__(self, path: str | Path, meta: dict | None = None, require: tuple[str, ...] = ()):
        """`require` : champs de `meta` qui doivent déjà figurer dans le cache. Sans eux, le
        cache est refusé au lieu d'être adopté implicitement (adoption explicite :
        `scripts/adopt_skin_transform.py` pour la transformation peau)."""
        self.path = Path(path)
        self.meta = meta
        self.embeddings: dict[str, np.ndarray] = {}
        self.sources: dict[str, str] = {}  # clé -> empreinte du fichier image d'origine
        self.assumed_sources: set[str] = set()  # empreintes posées après coup (non prouvées)
        if not self.path.exists():
            return
        with np.load(self.path) as data:
            keys, X = data["keys"].tolist(), data["X"]
            stored = json.loads(str(data["meta"])) if "meta" in data.files else None
            if "source_sha256" in data.files:
                src, assumed = data["source_sha256"].tolist(), data["source_assumed"].tolist()
                if len(src) != len(keys) or len(assumed) != len(keys):
                    raise CacheMismatchError(f"Cache {self.path} : empreintes des sources mal alignées")
                self.sources = {k: s for k, s in zip(keys, src, strict=True) if s}
                self.assumed_sources = {k for k, a in zip(keys, assumed, strict=True) if a and k in self.sources}
        if X.ndim != 2 or len(keys) != len(X):
            raise CacheMismatchError(f"Cache {self.path} mal formé : {len(keys)} clés pour un tableau {X.shape}")
        if len(set(keys)) != len(keys):
            raise CacheMismatchError(f"Cache {self.path} : {len(keys) - len(set(keys))} clé(s) en double")
        if not np.isfinite(X).all():
            raise CacheMismatchError(f"Cache {self.path} : valeurs non finies (NaN ou infini)")
        self.embeddings = dict(zip(keys, X, strict=True))
        if meta is None:
            self.meta = stored
            return
        if stored is None:
            print(
                f"⚠ Cache sans empreinte ({self.path.name}) : supposé calculé avec la configuration actuelle "
                f"{meta}. Le supprimer en cas de doute."
            )
            stored = {}
        absent = [k for k in require if meta.get(k) is not None and stored.get(k) is None]
        if absent:
            raise CacheMismatchError(
                f"Cache {self.path} : {absent} absent(s) des métadonnées. Pas d'adoption implicite : "
                "contrôler un échantillon puis adopter explicitement (scripts/adopt_skin_transform.py)."
            )
        # Une valeur demandée à None (ex. checkpoint absent de la machine) n'est pas vérifiée.
        conflicts = {
            k: (stored[k], v) for k, v in meta.items() if v is not None and stored.get(k) is not None and stored[k] != v
        }
        if conflicts:
            raise CacheMismatchError(
                f"Cache {self.path} calculé avec une autre configuration ({conflicts} : en cache, demandé). "
                "Supprimer ce fichier (ou changer de dossier de cache) pour recalculer les embeddings."
            )
        unchecked = [k for k, v in meta.items() if v is None and stored.get(k) is not None]
        if unchecked:
            print(f"⚠ Cache {self.path.name} : {unchecked} non vérifié(s) (valeur inconnue sur cette machine).")
        self.meta = {**stored, **{k: v for k, v in meta.items() if v is not None or k not in stored}}
        # Une valeur ajoutée ici est une déclaration, pas une preuve de l'origine
        # des embeddings : elle sert à détecter les changements et reste marquée.
        adopted = {k for k in meta if meta[k] is not None and stored.get(k) is None}
        if adopted or stored.get(ASSUMED_KEY):
            self.meta[ASSUMED_KEY] = sorted(adopted | set(stored.get(ASSUMED_KEY, [])))
        if self.meta != stored:
            self.save()  # enregistre l'empreinte complétée : les prochains changements seront détectés

    def missing(self, keys: list[str]) -> list[str]:
        return [k for k in keys if k not in self.embeddings]

    def add(self, keys: list[str], X: np.ndarray, sources: list[str] | None = None) -> None:
        """`sources` : empreintes (`file_fingerprint`) des images, dans l'ordre des clés."""
        self.embeddings.update(zip(keys, X.astype(np.float32), strict=True))
        for k in keys:  # un embedding recalculé remplace l'ancienne empreinte
            self.sources.pop(k, None)
            self.assumed_sources.discard(k)
        if sources is not None:
            self.sources.update(zip(keys, sources, strict=True))

    def get(self, keys: list[str]) -> np.ndarray:
        return np.stack([self.embeddings[k] for k in keys])

    def check_sources(self, fingerprints: dict[str, str], adopt: bool = False) -> dict[str, int]:
        """Compare les empreintes enregistrées à celles des images présentes.

        Refuse le cache si une image a changé. Avec `adopt`, pose l'empreinte actuelle
        sur les embeddings qui n'en ont pas, marquée « supposée », et enregistre le cache.
        Les clés du cache absentes de `fingerprints` ne sont pas contrôlées.
        """
        changed = [k for k, fp in fingerprints.items() if k in self.sources and self.sources[k] != fp]
        if changed:
            raise CacheMismatchError(
                f"Cache {self.path} : {len(changed)} image(s) modifiée(s) depuis le calcul de leur embedding, "
                f"dont {changed[:3]}. Supprimer ces embeddings (ou le cache) pour les recalculer."
            )
        new = [k for k in fingerprints if k in self.embeddings and k not in self.sources]
        if adopt and new:
            self.sources.update({k: fingerprints[k] for k in new})
            self.assumed_sources.update(new)
            self.save()
        checked = [k for k in fingerprints if k in self.sources]
        return {
            "verified": sum(k not in self.assumed_sources for k in checked),
            "assumed": sum(k in self.assumed_sources for k in checked),
            "without_fingerprint": len(new) if not adopt else 0,
            "not_checked": sum(k not in fingerprints for k in self.embeddings),
        }

    def save(self) -> None:
        """Écriture dans un fichier temporaire puis renommage : un run coupé
        (déconnexion Colab) ne laisse pas un cache à moitié écrit."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp.npz")
        keys = list(self.embeddings)
        extra = {} if self.meta is None else {"meta": np.array(json.dumps(self.meta, sort_keys=True))}
        if self.sources:
            extra["source_sha256"] = np.array([self.sources.get(k, "") for k in keys])
            extra["source_assumed"] = np.array([k in self.assumed_sources for k in keys])
        np.savez(tmp, keys=np.array(keys), X=np.stack([self.embeddings[k] for k in keys]), **extra)
        os.replace(tmp, self.path)


def cache_file_name(dataset: str, preprocess: str, image_size: int, checkpoint: str | Path) -> str:
    return f"{dataset}_{preprocess}_{image_size}_{Path(checkpoint).stem}.npz"


# Nom de fichier du checkpoint de chaque modèle, et empreinte quand elle est connue
# sans le fichier (Green : release publique ; RETFound : poids pas toujours présents).
CHECKPOINT_STEMS = {
    "retfound": "RETFound_mae_natureCFP",
    "green": "retfoundgreen_statedict",
    "dinov2": "dinov2_vitb14_timm",
    "dinov2-large": "dinov2_vitl14_timm",
    "panderm": "panderm_large",
}
KNOWN_CHECKPOINTS = {"green": "431de5dbc1bebbb3", "panderm": "23405e92f853c6f7"}  # PanDerm : fichier Google Drive
NATIVE_SIZES = {"retfound": 224, "green": 392, "dinov2": 224, "dinov2-large": 224, "panderm": 224}
# Modèles servis sur la peau : embeddings calculés avec `skin_tensor` (SKIN_TRANSFORM),
# pas avec le prétraitement du fond d'œil.
SKIN_BACKBONES = {"dinov2", "dinov2-large", "panderm"}


def cache_meta(backbone: str, preprocess: str, size: int) -> tuple[dict, tuple[str, ...]]:
    """Contrat d'un cache du chargeur commun, et champs à exiger sans adoption implicite."""
    meta = {"checkpoint_sha256": KNOWN_CHECKPOINTS.get(backbone), "preprocess": preprocess, "image_size": size}
    if backbone in SKIN_BACKBONES:
        from src.data.isic_dataset import SKIN_TRANSFORM

        if preprocess != "none":
            raise ValueError(f"modèle peau {backbone!r} : prétraitement 'none' attendu, reçu {preprocess!r}")
        return {**meta, "transform": SKIN_TRANSFORM}, ("transform",)
    from src.data.fundus_preprocess import PREPROCESS_VERSION

    return {**meta, "preprocess_version": PREPROCESS_VERSION}, ()


def load_embeddings(
    directory: str | Path,
    dataset: str,
    keys: list[str],
    backbone: str = "retfound",
    preprocess: str = "crop-mask",
    image_size: int | None = None,
) -> np.ndarray:
    """Chargeur commun des analyses : refuse un cache calculé avec une autre
    configuration (taille, checkpoint quand il est connu ; fond d'œil : prétraitement
    et sa version ; peau : transformation `SKIN_TRANSFORM`, exigée) ou auquel
    manquent des images."""
    if backbone not in CHECKPOINT_STEMS:
        raise ValueError(f"modèle {backbone!r} inconnu, attendu parmi {sorted(CHECKPOINT_STEMS)}")
    size = image_size or NATIVE_SIZES[backbone]
    meta, require = cache_meta(backbone, preprocess, size)
    path = Path(directory) / f"{dataset}_{preprocess}_{size}_{CHECKPOINT_STEMS[backbone]}.npz"
    cache = EmbeddingCache(path, meta=meta, require=require)
    missing = cache.missing(keys)
    if missing:
        raise CacheMismatchError(f"{path.name} : {len(missing)} image(s) absente(s), dont {missing[:3]}")
    return cache.get(keys).astype(np.float32)


def load_checked(path: str | Path, keys: list[str], expected: dict) -> tuple[np.ndarray, dict]:
    """Lecture seule d'un cache hors chargeur commun (constat F5 de l'audit du 20 nov. 2026).

    Mêmes contrôles de structure qu'`EmbeddingCache` (forme, clés uniques, valeurs finies),
    puis chaque champ de `expected` doit figurer à l'identique dans les métadonnées : pas
    d'adoption implicite, rien n'est réécrit. Renvoie (embeddings dans l'ordre de `keys`,
    métadonnées enregistrées)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if not expected:
        raise ValueError("contrat attendu vide : provenance invérifiable")
    cache = EmbeddingCache(path)
    stored = cache.meta or {}
    wrong = {k: (stored.get(k), v) for k, v in expected.items() if stored.get(k) != v}
    if wrong:
        raise CacheMismatchError(f"Cache {path} : provenance incompatible {wrong} (en cache, attendu)")
    missing = cache.missing(keys)
    if missing:
        raise CacheMismatchError(f"{path.name} : {len(missing)} image(s) absente(s), dont {missing[:3]}")
    return cache.get(keys).astype(np.float32), stored


def load_complete(path: str | Path, keys: list[str], meta: dict) -> np.ndarray:
    """Embeddings déjà calculés : aucun recalcul, toutes les clés exigées, contrat `meta` vérifié.

    Réunit les trois copies de `cached` des scripts PanDerm (23 nov. 2026), sans changement de calcul."""
    cache = EmbeddingCache(path, meta=meta)
    missing = cache.missing(keys)
    if missing:
        raise FileNotFoundError(f"{path} : {len(missing)} embedding(s) absent(s), dont {missing[:3]}")
    return cache.get(keys)
