# Plan : validation externe de la localisation des lésions

**Statut : proposé le 1er décembre 2026 ; validé par le tuteur le 1er décembre 2026, avant
tout téléchargement et tout calcul, avec une consigne : utiliser une base qui ne demande
aucune demande d'accès. La base principale devient donc DDR (voir « Choix de la base »).** Plan J60 (validation externe de la localisation, relevée par l'audit du
1er décembre).

## Pourquoi

La segmentation des lésions (cartes de `predict.py --explain`) n'est mesurée que sur
IDRiD : 54 images d'apprentissage, 27 de test, un seul centre indien, toutes malades. Sur le
test, Green dépasse nettement la position seule pour les exsudats durs (AP 0,651 contre
0,140) et le disque optique (0,919 contre 0,219), beaucoup moins pour les hémorragies (0,309)
et les microanévrismes (0,083). Question : la segmentation apprise sur IDRiD, **appliquée
sans réapprentissage**, dépasse-t-elle encore la position seule sur un autre centre ?

## Bases candidates (pages officielles lues le 1er décembre)

| Base | Masques | Origine | Accès et licence | Point d'attention |
|---|---|---|---|---|
| e-ophtha (ADCIS, OPHDIAT) | EX : 47 images avec exsudats + 35 sans lésion ; MA : 148 images avec microanévrismes ou petites hémorragies + 233 sans | France, réseau de télémédecine | formulaire, lien valable 7 jours ; recherche non commerciale, aucune redistribution | pas d'exsudats mous ; regroupement par visite de patient fourni |
| FGADR (IIAI) | 1 842 images : MA, HE, EX, SE, IRMA, NV | surtout Émirats arabes unis | accord signé envoyé par e-mail aux auteurs ; recherche non commerciale, aucune redistribution | délai de réponse inconnu |
| **DDR** (Nankai) | EX, HE, MA, SE (effectifs à relever dans l'article) | Chine | téléchargement direct ; CC BY-NC-SA 4.0 | **fait partie du pré-entraînement de Green** (constat du 13 nov.) : mesure non aveugle pour Green |

**Choix de la base (consigne du tuteur du 1er décembre)** : e-ophtha et FGADR demandent un
formulaire ou un accord signé ; seule **DDR** se télécharge directement (CC BY-NC-SA 4.0).
DDR devient la base principale. Elle compte 757 images avec masques de lésions d'après
l'article (EX, HE, MA, SE ; effectifs vérifiés au téléchargement, avant tout calcul). Elle
fait partie du pré-entraînement de Green (images sans masques, apprentissage
auto-supervisé) : la mesure n'est pas aveugle pour Green, et la comparaison avec RETFound
sert de contrôle. e-ophtha et FGADR restent des pistes si le projet demande ces accès plus
tard.

## Méthode (fixée avant calcul)

1. **Modèles et têtes inchangés** : les régressions logistiques par case apprises sur les
   54 images d'apprentissage d'IDRiD (Green, grille native ; RETFound en comparaison),
   appliquées telles quelles. Aucun réapprentissage, aucun réglage.
2. **Prétraitement identique à IDRiD** (même redimensionnement, même masque de rétine, même
   grille de 56×56 ; une case est positive dès un pixel de lésion, comme sur IDRiD).
3. **Mesure** : précision moyenne (AP) par type de lésion présent dans la base, sur la
   rétine, comparée à la **référence de position** (fréquence de la lésion à chaque position
   dans l'apprentissage IDRiD, qui ne regarde pas l'image).
4. Quasi-doublons fusionnés avant le bootstrap (cosinus ≥ 0,999), y compris avec IDRiD : une
   image de DDI presque identique à une image d'apprentissage d'IDRiD est retirée.
5. IC à 95 % par bootstrap (1 000 tirages, graine 42), écarts appariés. DDR ne fournit pas
   d'identifiant patient : regroupement par image et quasi-doublon, comme pour DDI.

## Critères (fixés avant calcul)

- **Principal** (DDR, exsudats durs, Green) : la localisation est jugée **transférable** si
  la borne basse de l'IC de l'écart AP Green − position dépasse 0,10.
- **Secondaires, descriptifs** : hémorragies, exsudats mous et microanévrismes (AP faible
  attendue pour ces derniers, comme sur IDRiD) ; même écart pour RETFound, dont le
  pré-entraînement ne contient pas DDR ; Green − RETFound.

## Biais et limites déclarés à l'avance

- DDR fait partie du pré-entraînement de Green : un bon résultat de Green pourrait en partie
  venir de là ; RETFound sert de contrôle.
- Les masques ne suivent pas exactement la même convention qu'IDRiD (contour, lésions
  minuscules) ; ce décalage joue contre le transfert et n'est pas corrigé.
- Le pré-entraînement de RETFound (MEH-MIDAS et Kaggle EyePACS seulement, vérifié pour le
  [plan glaucome](glaucome.md)) ne contient pas DDR : RETFound est aveugle à DDR.
- Mesure par case de 56×56, pas au pixel : elle juge la zone, pas le contour.

## Conséquences prévues

- **Critère atteint** : la limite du README devient « validée sur un second centre pour les
  exsudats durs », avec les chiffres ; rien ne change dans `predict.py`.
- **Critère non atteint** : les cartes de `--explain` restent présentées comme une aide
  visuelle non validée hors d'IDRiD.
- Aucune image ni aucun masque n'est versionné (licences) ; seuls des totaux sont publiés.

## Prérequis

- Validation du plan par le tuteur (faite le 1er décembre, base sans demande d'accès).
- Téléchargement direct de DDR (Google Drive des auteurs), archives supprimées après
  extraction ; seule la partie « segmentation des lésions » est gardée.
- Script écrit et commité avant le calcul ; passage unique.
- Calcul : quelques minutes (représentations de quelques centaines d'images, environ 0,5 s
  par image).
