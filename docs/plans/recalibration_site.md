# Plan : recaler les probabilités de rétinopathie sur un nouveau site

**Statut : proposé le 1er décembre 2026, validé tel quel par le tuteur le 1er décembre 2026,
avant tout calcul.** Plan J60 (calibration hors site, relevée par l'audit du 1er décembre).

## Pourquoi

Le [plan score de confiance](score_de_confiance.md#résultat-passage-unique-du-26-novembre-2026)
a montré que, hors du site d'apprentissage, les probabilités de rétinopathie de la tête
servie (`--dr-screening`, RETFound-Green) sont mal calibrées : ECE 0,117 sur DeepDRiD et
0,108 sur Messidor-2, contre 0,02 à 0,03 sur RFMiD et ODIR. Le score affiché ne peut donc
pas être lu comme une probabilité sur un autre site.

`docs/ADAPTATION_SITE.md` propose de recaler le **seuil** sur les images du site. Question
de ce plan : un recalage des **probabilités** sur quelques dizaines de patients du site
suffit-il à les rendre lisibles, et combien de patients faut-il ?

## Données (déjà sur le poste)

| Base | Images | Patients | Prédictions |
|---|---|---|---|
| DeepDRiD | 2 000 | 500 | `results/confirmation_deepdrid.npz` (passage du 20 nov.) |
| Messidor-2 | 1 744 | 874 | `results/confirmation_messidor2.npz` (passage du 16 nov.) |

Score : `p_dr_screening` de la tête servie, déjà calculé ; étiquette : stade ≥ 1. Aucune
nouvelle représentation ni nouvelle tête.

## Méthode (fixée avant calcul)

1. Dans chaque base, découpage **par patient** : 30 % pour le recalage, 70 % pour
   l'évaluation (`GroupShuffleSplit`, graine 0).
2. **Recalage de Platt** : régression logistique à deux paramètres sur le logit du score,
   apprise sur la partie recalage seulement. Une seule méthode, aucun réglage.
3. **Mesure** sur la partie évaluation : ECE à 15 classes d'égal effectif
   (`expected_calibration_error`, comme le 26 novembre), avant et après recalage, et écart
   après − avant.
4. **Effectif nécessaire** (descriptif) : recalage refait avec 25, 50 et 100 patients tirés
   dans la partie recalage (20 tirages par effectif, graines 0 à 19), ECE mesurée sur la même
   partie évaluation ; médiane et étendue.
5. **Décisions inchangées** : le recalage est monotone, l'AUROC ne change pas ; le seuil servi
   est transformé de la même façon, et le script vérifie que les décisions (adresser ou non)
   sont identiques avant et après.
6. IC à 95 % par bootstrap sur les patients (1 000 tirages, graine 42), écart apparié sur les
   mêmes tirages.

## Critère (fixé avant calcul)

Le recalage est jugé **utile pour un nouveau site** si, **sur les deux bases**, l'ECE après
recalage est au plus 0,05 **et** la borne haute de l'IC de l'écart après − avant est
négative.

## Biais et limites déclarés à l'avance

- Les deux bases ont déjà servi (confirmation, score de confiance) ; leur ECE avant recalage
  est connue. Aucun choix de ce plan ne dépend de leurs résultats détaillés.
- Le recalage et l'évaluation viennent du même site : c'est le scénario visé (un site recale
  sur ses propres images), pas un transfert vers un troisième site.
- L'ECE dépend du nombre d'intervalles ; 15 est repris du plan du 26 novembre, sans choix
  nouveau.
- La rétinopathie seule est traitée. Le mélanome est déjà bien calibré sur MILK10k (ECE
  0,022) ; le glaucome n'a pas de seuil transposable (PAPILA), question distincte.

## Conséquences prévues

- **Critère atteint** : `docs/ADAPTATION_SITE.md` ajoute l'étape « recaler les probabilités »
  avec l'effectif mesuré ; le README garde la limite « mal calibré hors site sans recalage ».
  Une option de `predict.py` qui charge un recalage par site demanderait un second plan.
- **Critère non atteint** : la limite reste ; le score n'est jamais présenté comme une
  probabilité hors du site d'apprentissage.
- Aucun résultat par image n'est publié ; seuls des totaux.

## Hors de ce plan

La **validation externe de la localisation** (cartes de `--explain`, mesurées seulement sur
IDRiD) demande une base avec des masques de lésions d'experts qui n'est pas sur le poste ;
elle fera l'objet d'un plan séparé après le choix de la base et la vérification de sa licence.

## Prérequis et coût

- Validation du plan par le tuteur.
- Script écrit et commité avant la validation, lancé une seule fois après ; il refusera de
  réécrire son résultat.
- Calcul : quelques secondes.

## Résultat (passage unique du 1er décembre 2026)

Calculé une seule fois à 16 h 06, juste après le commit du script (`960f889`), après la
validation du plan (`scripts/recalibration_site.py`, `results/recalibration_site.json`,
totaux seulement). Les décisions au seuil servi sont identiques avant et après recalage sur
les deux bases (vérifié par le script).

| ECE sur la partie évaluation | DeepDRiD (350 patients, 1 400 images) | Messidor-2 (612 patients, 1 222 images) |
|---|---|---|
| Avant recalage | 0,119 | 0,127 |
| **Après recalage de Platt** | **0,028** | **0,075** |
| Écart après − avant [IC 95 %] | −0,091 [−0,104 ; −0,043] | −0,052 [−0,056 ; −0,027] |
| Critère (≤ 0,05 et amélioration démontrée) | atteint | **non atteint** |

- **Critère non atteint** (il fallait les deux bases) : le recalage améliore nettement la
  calibration partout, mais ne la ramène sous 0,05 que sur DeepDRiD.
- Effectif nécessaire (ECE médiane sur 20 tirages, étendue) :

  | Patients de recalage | DeepDRiD | Messidor-2 |
  |---|---|---|
  | 25 | 0,059 [0,024 ; 0,111] | 0,101 [0,058 ; 0,210] |
  | 50 | 0,041 [0,023 ; 0,073] | 0,106 [0,055 ; 0,172] |
  | 100 | 0,031 [0,026 ; 0,043] | 0,089 [0,060 ; 0,129] |

  Sur DeepDRiD, une cinquantaine de patients suffit en médiane ; sur Messidor-2, même 100
  patients laissent l'ECE vers 0,09, et 25 patients donnent un résultat très variable.
- Lecture : un recalage à deux paramètres ne corrige qu'un décalage global. Sur Messidor-2,
  l'erreur restante n'est pas de ce type ; ce plan ne dit pas laquelle.

**Conséquence, appliquée comme prévue** : la limite reste — le score de rétinopathie n'est
jamais présenté comme une probabilité hors du site d'apprentissage. `docs/ADAPTATION_SITE.md`
n'ajoute pas d'étape de recalage des probabilités ; le recalage du seuil, lui, reste prévu.
