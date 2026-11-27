# Plan : valider le socle modulaire sur deux modalités (J90)

**Statut : proposé et validé par le tuteur le 26 novembre 2026, avant tout calcul.**

## Pourquoi

Le point J90 « socle modulaire validé sur 2 modalités (rétine + dermato) » n'a pas encore de
définition écrite de ce qui le rend « validé ». Ce plan la fixe à l'avance. Il ne demande
aucune nouvelle analyse scientifique : seulement un contrôle de bout en bout et une note.

## Ce que « validé » veut dire (critères fixés)

Pour **chacune** des deux têtes servies (`--dr-screening`, `--skin`) :

| # | Critère | Preuve attendue | État au 26 nov. |
|---|---|---|---|
| 1 | Servie par le même socle : registre, contrat tête ↔ prétraitement, seuils liés par empreinte, même format de sortie | `src/pipeline/registry.py`, `tests/test_registry.py`, `OUTPUT_SCHEMA` de `predict.py` | fait |
| 2 | Validation externe avec un critère fixé avant calcul et atteint | rétine : Messidor-2 et DeepDRiD ; peau : DERM12345 | fait |
| 3 | Contrôle qualité propre à la modalité, calibré sur des images réelles | fond d'œil : flou + `--quality-warning` (DDR) ; peau : flou ISIC 2019 | fait |
| 4 | Type d'image vérifié par le routeur, en avertissement | `docs/MODALITE.md` (998/1 000) | fait, avec la limite photo/dermoscopie |
| 5 | `predict.py` redonne les scores de la validation, image par image | rétine : 20 images ODIR (≤ 10⁻⁶) ; peau : 5 images ISIC 2019 (3×10⁻⁶) ; sur base externe : voir le résultat ci-dessous | fait le 26 nov. |
| 6 | Limites d'usage écrites (fiche modèle, README) | `docs/MODEL_CARD.md` : sous-groupes, calibration hors site, dermoscopie seulement | fait |

## Ce qui reste à faire (après validation)

**Contrôle de bout en bout sur base externe (critère 5)** : `scripts/socle_check.py`, sur CPU.

- Images : 20 par tête, tirées avec la graine 42 dans une base externe déjà archivée
  (rétine : Messidor-2 ; peau : MILK10k).
- Pour chacune, il passe l'image par `predict.py` (préréglage servi, options par défaut)
  et compare le score à celui archivé.
- **Critère** : écart maximal ≤ 10⁻⁵ et même décision pour les 40 images.
- Sortie : `results/socle_check.json`, avec les totaux et les empreintes, sans aucune image.

**Note de synthèse** : une page dans `docs/MODULARITE.md` qui reprend le tableau ci-dessus,
avec ses preuves. Le point J90 est coché si les six critères sont remplis.

## Ce que ce plan ne couvre pas

- Une **troisième modalité** : elle relève de l'arbitrage J90 de la 3e indication.
- La **validation clinique** : le socle est validé techniquement, pas cliniquement.

## Résultat (passage unique du 26 novembre 2026)

Contrôle calculé une seule fois le 26 novembre au soir (18 h 55), après la validation du
plan (`scripts/socle_check.py`, `results/socle_check.json`).

| Tête servie | Base externe | Images | Scores comparés | Écart maximal | Décisions différentes | Images refusées |
|---|---|---|---|---|---|---|
| `--dr-screening` | Messidor-2 | 20 | 20 | 6,0×10⁻⁷ | 0 | 0 |
| `--skin` | MILK10k (dermoscopie) | 20 | 160 (8 classes) | 1,6×10⁻⁶ | 0 | 0 |

**Critère atteint** (≤ 10⁻⁵ et même décision pour les 40 images). Les six critères du plan
sont remplis : le point J90 « socle modulaire validé sur 2 modalités » est coché. Note de
synthèse : [`docs/MODULARITE.md`](../MODULARITE.md#validation-sur-deux-modalités-26-novembre-2026).
