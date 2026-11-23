"""Constat F5 (audit du 20 nov. 2026) : caches qualité validés avant tout calcul."""

import json

import numpy as np
import pytest

from scripts.quality_backbone_comparison import CONTRACTS, embeddings
from scripts.quality_ddr_validation import DDR_CACHE, load_cache
from src.models.embedding_cache import CacheMismatchError, load_checked


def _cache(path, keys, X, meta):
    np.savez(path, keys=np.array(keys), X=np.asarray(X, np.float32), meta=json.dumps(meta))
    return path


def test_duplicated_key_is_refused(tmp_path):
    path = _cache(tmp_path / "c.npz", ["k", "k"], [[0.0], [1.0]], DDR_CACHE)
    with pytest.raises(CacheMismatchError, match="double"):
        load_cache(path, ["k"], DDR_CACHE)


def test_cache_of_another_backbone_is_refused(tmp_path):
    path = _cache(tmp_path / "c.npz", ["a"], [[0.0]], CONTRACTS["green"])
    with pytest.raises(CacheMismatchError, match="provenance"):
        embeddings(path, ["a"], "retfound")
    with pytest.raises(CacheMismatchError, match="provenance"):
        load_cache(path, ["a"], DDR_CACHE)


def test_non_finite_missing_keys_and_empty_contract_are_refused(tmp_path):
    with pytest.raises(CacheMismatchError, match="non finies"):
        load_checked(_cache(tmp_path / "n.npz", ["a"], [[np.nan]], DDR_CACHE), ["a"], DDR_CACHE)
    ok = _cache(tmp_path / "ok.npz", ["a", "b"], [[0.0], [1.0]], DDR_CACHE)
    with pytest.raises(CacheMismatchError, match="absente"):
        load_checked(ok, ["a", "z"], DDR_CACHE)
    with pytest.raises(ValueError):
        load_checked(ok, ["a"], {})


def test_conforming_cache_is_read_in_key_order_without_rewrite(tmp_path):
    path = _cache(tmp_path / "ok.npz", ["a", "b"], [[0.0], [1.0]], DDR_CACHE)
    before = path.read_bytes()
    X, meta = load_checked(path, ["b", "a"], DDR_CACHE)
    assert X[:, 0].tolist() == [1.0, 0.0] and meta == DDR_CACHE
    assert path.read_bytes() == before
