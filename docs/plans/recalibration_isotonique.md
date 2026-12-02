# Plan : recalage plus souple des probabilités de rétinopathie, sur une base neuve

**Statut : proposé le 1er décembre 2026 au soir ; accord de Marc pour le lancer. Commité avant
tout calcul (mercredi 2 décembre), présenté au tuteur au point du 2 décembre.**

## Pourquoi

Le [recalage de Platt](recalibration_site.md#résultat-passage-unique-du-1er-décembre-2026)
ramène l'ECE de 0,119 à 0,028 sur DeepDRiD, mais seulement de 0,127 à 0,075 sur Messidor-2 :
un recalage à deux paramètres ne corrige qu'un décalage global. Question : une méthode plus
souple, la **régression isotonique** (fonction croissante quelconque), fait-elle mieux sur
une base qui n'a jamais servi à la calibration ?

DeepDRiD et Messidor-2 sont exclues : leurs résultats sont connus, les reprendre reviendrait à
régler la méthode sur elles.

## Données

**IDRiD, gradation** (Inde, CC BY 4.0, sur le poste) : 516 images, stade de rétinopathie de 0
à 4 ; prédictions de la tête servie déjà archivées (`results/confirmation_idrid.npz`, passage
du 13 novembre, qui ne mesurait pas la calibration). Étiquette : stade ≥ 1. IDRiD ne donne
pas d'identifiant patient : une image = un groupe, quasi-doublons non disponibles dans
l'archive (limite déclarée).

## Méthode (fixée avant calcul)

1. Découpage 30 % recalage / 70 % évaluation (`GroupShuffleSplit`, graine 0), comme le plan
   précédent.
2. **Méthode principale : régression isotonique** (`IsotonicRegression`, croissante, bornée
   à [0, 1], hors bornes ramenées au bord), apprise sur la partie recalage.
3. **Comparaison, descriptive** : Platt (même code que le plan précédent).
4. ECE à 15 classes d'égal effectif (`expected_calibration_error`) sur la partie évaluation,
   avant et après ; écart apparié après − avant, IC à 95 % par bootstrap sur les images
   (1 000 tirages, graine 42).
5. Décisions : l'isotonique est croissante mais pas strictement ; le script compte les images
   dont la décision au seuil servi changerait (aucune n'est attendue en cas d'égalités hors
   du seuil) et le rapporte.

## Critère (fixé avant calcul)

La régression isotonique est jugée **utile** si, sur IDRiD, l'ECE après recalage est au plus
0,05 **et** la borne haute de l'IC de l'écart après − avant est négative. Si l'ECE avant
recalage est déjà au plus 0,05, le résultat est seulement descriptif (rien à corriger).

## Biais et limites déclarés à l'avance

- 516 images seulement : environ 155 pour le recalage, ce qui est peu pour une méthode
  souple ; l'IC sera large.
- IDRiD est très malade (environ deux tiers d'images avec rétinopathie) : prévalence très
  différente d'un dépistage.
- IDRiD a servi le 13 novembre à comparer Green et RETFound (AUROC), pas à la calibration.
- Le choix d'une méthode plus souple vient de l'échec de Platt sur Messidor-2 : c'est une
  nouvelle hypothèse, testée sur une base neuve, pas un réglage.

## Conséquences prévues

- **Critère atteint** : `docs/ADAPTATION_SITE.md` décrit le recalage isotonique comme une
  option à confirmer chez un partenaire (une seule base, petite). Rien ne change dans
  `predict.py`.
- **Critère non atteint** : la limite reste ; le score n'est jamais présenté comme une
  probabilité hors site, et seul le seuil est recalé par site.

## Coût

Quelques secondes.
