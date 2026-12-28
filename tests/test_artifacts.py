from pathlib import Path

from src.pipeline.artifacts import MANIFEST, digest, verify
from src.pipeline.registry import REGISTRY


def test_release_manifest_matches_registry():
    for name in ("dr_screening", "dr_screening_green", "skin"):
        entry = REGISTRY[name]
        assert MANIFEST["profiles"][name] == [p.as_posix() for p in (entry.head, entry.thresholds, entry.checkpoint)]
    for name, expected in MANIFEST["sha256"].items():
        if not name.startswith("third_party/"):
            assert digest(Path(name)) == expected
    assert MANIFEST["version"] in Path("pyproject.toml").read_text(encoding="utf-8")


def test_missing_or_changed_file_is_reported(tmp_path):
    assert "absent" in verify(tmp_path, ["grade"])[0]
    path = tmp_path / MANIFEST["profiles"]["grade"][0]
    path.parent.mkdir()
    path.write_bytes(b"bad")
    assert "empreinte différente" in verify(tmp_path, ["grade"])[0]
