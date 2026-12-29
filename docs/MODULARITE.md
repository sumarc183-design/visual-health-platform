# Modularité : têtes servies et ajout d'une modalité

Le socle sépare trois couches : un **modèle figé** (RETFound, RETFound-Green, DINOv2,
PanDerm) qui transforme l'image en vecteur, une **tête linéaire** apprise sur ces vecteurs,
et des **seuils** de décision liés à cette tête. Ajouter une maladie ou une modalité revient
à ajouter une tête et ses seuils, sans réentraîner le modèle figé. K1, servi pour la rétinopathie
depuis le 29 décembre, est un réseau classique réappris en entier ; il suit le même chemin :
corps figé hors dépôt, dernière couche servie comme une tête, seuils liés à cette tête.

## Registre des têtes servies

[`src/pipeline/registry.py`](../src/pipeline/registry.py) est la liste unique de ce que
`predict.py` sert : tête, modèle figé, seuils, politique de seuil, type d'image, option de la
ligne de commande, avertissement et décision qui l'a retenue.

| Entrée | Type d'image | Option | Statut |
|---|---|---|---|
| `dr_screening` | fond d'œil | `--dr-screening` | servi (K1 depuis le 29 déc.) |
| `dr_screening_green` | fond d'œil | `--head` explicite | sur demande (V, dépistage précédent) |
| `skin` | dermoscopie | `--skin` | servi |
| `glaucoma` | fond d'œil | `--glaucoma` | local (tête non distribuée, 7 déc.) |
| `retina_rfmid` | fond d'œil | `--head` explicite | sur demande |
| `retina_odir` | fond d'œil | `--head` explicite | sur demande |

`tests/test_registry.py` vérifie pour chaque entrée que la tête existe, que son type d'image
est celui déclaré, qu'elle correspond au prétraitement exécuté et que ses seuils lui sont
liés (`head_sha256`). Une entrée « local » (tête gardée hors du dépôt)
est contrôlée sur le poste qui la possède et sautée ailleurs ; sans ses fichiers, son option
s'arrête avec un message qui dit comment les construire.

**Troisième indication ajoutée sans toucher au code d'inférence (7 décembre 2026).** Le glaucome
(tête RETFound apprise sur AIROGS, plan `plans/glaucome.md`) passe par le même chemin que les
deux premières : une entrée du registre, son contrat, ses seuils liés, une option de
`predict.py`. Chargement, prétraitement, inférence et contrôles n'ont pas changé ; seuls le
registre (une entrée et le statut « local ») et les options de `predict.py` ont été modifiés. La tête du 27 novembre est recopiée telle
quelle (`scripts/save_glaucoma_head.py`), et `predict.py` redonne le score de la mesure sur
20 images d'ODIR (écart maximal 1,2×10⁻⁵).

## Ajouter une tête sur une modalité existante

1. Calculer les embeddings du jeu dans le cache (`scripts/extract_embeddings.py`, ou le
   chargeur du jeu dans `src/data/`).
2. Apprendre la tête (`fit_head` de `src/models/classifier_head.py`) avec un découpage par
   patient, et l'enregistrer dans `heads/` avec son contrat (modèle, prétraitement, taille,
   classes, type d'image), sur le modèle de `scripts/save_panderm_skin_head.py`.
3. Choisir les seuils sur la validation (`scripts/decision_metrics.py`) : le fichier
   `results/decision_<nom>.json` porte l'identité de la tête.
4. Écrire le plan de validation **avant** de regarder le test, puis mesurer sur un jeu
   externe.
5. Ajouter l'entrée au registre ; `tests/test_registry.py` la contrôle automatiquement.
6. Si elle doit avoir une option dédiée : ajouter l'option dans `predict.py` et son
   préréglage `REGISTRY["<nom>"].preset()`.

## Ajouter une modalité

En plus des étapes ci-dessus :

| Où | Quoi |
|---|---|
| `src/pipeline/inference.py` | `MODALITIES`, la règle modalité ↔ prétraitement de `check_head_pipeline`, et la préparation de l'image (`image_tensor`) |
| `src/pipeline/quality_control.py` | Contrôle qualité propre à la modalité, seuil calibré sur des images réelles |
| `src/models/embedding_cache.py` | Modèle figé : nom du checkpoint, empreinte, taille native, transformation |
| `src/pipeline/modality_classifier.py`, `scripts/train_modality_router_v2.py` | Nouvelle classe du routeur de modalité, réentraîné et revalidé |
| `docs/DROITS_DONNEES.md`, `THIRD_PARTY_NOTICES.md` | Licence des données et du modèle figé |
| `docs/MODEL_CARD.md` | Usage prévu, limites, validations |

Le routeur ne fait qu'avertir : la modalité reste déclarée par la tête choisie.

## Validation sur deux modalités (26 novembre 2026)

Point J90, selon le plan validé par le tuteur ([`plans/socle_modulaire.md`](plans/socle_modulaire.md)).
Les deux têtes servies, fond d'œil et dermoscopie, remplissent les six critères :

| Critère | Rétinopathie (`--dr-screening`, V à cette date) | Peau (`--skin`) |
|---|---|---|
| Même socle (registre, contrat, seuils liés, format de sortie) | oui (`tests/test_registry.py`) | oui |
| Validation externe, critère fixé avant calcul | Messidor-2 et DeepDRiD | DERM12345 (mélanome 0,947) |
| Contrôle qualité propre, sur images réelles | flou + avertissement appris (DDR) | flou (ISIC 2019) |
| Type d'image vérifié (routeur, avertissement) | oui | oui (sans distinguer photo et dermoscopie) |
| `predict.py` redonne les scores archivés sur base externe | Messidor-2 : écart ≤ 6×10⁻⁷ | MILK10k : écart ≤ 1,6×10⁻⁶ |
| Limites d'usage écrites | calibration hors site, spécificité | sous-groupes, dermoscopie seulement |

Le socle est validé **techniquement**, pas cliniquement. Une troisième modalité relève de
l'arbitrage J90 de la 3e indication.
