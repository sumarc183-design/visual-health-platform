"""Contrôle hors ligne des fichiers de la version candidate, avant installation ou démarrage."""

import argparse
import hashlib
import json
from pathlib import Path

MANIFEST = json.loads(Path(__file__).with_name("artifacts.json").read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(root, profiles):
    """Lire chaque fichier une fois, même si plusieurs profils le partagent."""
    errors = []
    for name in sorted({f for p in profiles for f in MANIFEST["profiles"][p]}):
        path = root / name
        try:
            if not path.is_file():
                errors.append(f"absent — {name}")
            elif digest(path) != MANIFEST["sha256"][name]:
                errors.append(f"empreinte différente — {name}")
        except OSError:
            errors.append(f"illisible — {name}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=sorted(MANIFEST["profiles"]),
        default=["dr_screening", "router", "patient", "grade", "maps", "skin"],
    )
    args = parser.parse_args()
    errors = verify(args.root, args.profiles)
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print("Visual Health", MANIFEST["version"], "— fichiers vérifiés pour", ", ".join(args.profiles))


if __name__ == "__main__":
    main()
