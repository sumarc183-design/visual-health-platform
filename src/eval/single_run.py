"""Passage unique d'un test : réservé avant le calcul, rapport écrit d'un seul coup.

    with single_run(RESULT) as save:
        ...            # lecture des étiquettes et calcul
        save(report)

Un second lancement est refusé, même simultané, et un second `save` aussi. Après une erreur, le
fichier `.en_cours` reste : le test a peut-être été lu, c'est à l'auteur du plan de décider de le
relancer, en l'écrivant.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def single_run(result: str | Path) -> Iterator:
    result = Path(result)
    marker, draft = (result.with_name(result.name + suffix) for suffix in (".en_cours", ".tmp"))
    try:
        with open(marker, "x", encoding="utf-8") as handle:  # création exclusive
            handle.write(f"processus {os.getpid()}\n")
    except FileExistsError as error:
        raise SystemExit(f"{marker} existe : passage en cours ou interrompu, rien n'est relancé") from error
    if result.exists():
        marker.unlink()
        raise SystemExit(f"{result} existe déjà : passage unique, rien n'est réécrit")

    def save(report: dict) -> None:
        if result.exists():
            raise RuntimeError(f"{result} est déjà écrit : un seul rapport par passage")
        text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        draft.write_text(text, encoding="utf-8", newline="\n")  # LF partout : même empreinte sous Windows et Linux
        os.replace(draft, result)

    yield save
    if not result.exists():
        raise SystemExit(f"aucun rapport écrit ; {marker} est conservé")
    marker.unlink()
