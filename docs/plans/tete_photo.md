# Plan : tête « photo » pour les photos cliniques et de smartphone

**Statut : proposé le 1er décembre 2026, à valider par le tuteur avant tout calcul.** Aucune
tête n'est apprise et aucun score n'est calculé avant cette validation.

## Pourquoi

Le [plan photos cliniques](photos_cliniques.md) a montré que la tête peau servie (PanDerm P,
apprise sur la dermoscopie d'ISIC 2019) ne se transpose pas aux photos :

- PAD-UFES-20 (smartphone) : AUROC « cancer » 0,594 [0,567 ; 0,622] ;
- DDI (photos cliniques) : AUROC « malin » 0,583 [0,532 ; 0,634], proche du hasard dans tous
  les phototypes.

En revanche, une tête apprise **dans** PAD-UFES-20 atteint 0,924 [0,912 ; 0,936] (prédictions
hors pli). Les représentations PanDerm contiennent donc l'information utile ; c'est la tête,
apprise sur un autre type d'image, qui ne convient pas. Question : une tête apprise sur des
photos de smartphone se transpose-t-elle à des photos cliniques d'un autre pays ?

## Données

| Base | Rôle | Contenu |
|---|---|---|
| PAD-UFES-20 (Brésil, CC BY 4.0) | apprentissage, validation, test interne | 2 298 photos de smartphone, 1 373 patients, 6 classes (BCC, SCC, MEL, ACK, NEV, SEK) |
| DDI (États-Unis, Stanford AIMI) | **test externe**, jamais utilisé pour apprendre ni régler | 656 photos cliniques, 171 malignes ; phototypes I-II, III-IV, V-VI |

Les représentations PanDerm-Large des deux bases sont déjà en cache. Aucune nouvelle image
n'est nécessaire. Le contrôle du 1er décembre n'a trouvé aucun doublon entre ces bases et
ISIC 2019 ; un contrôle PAD-UFES-20 contre DDI est fait avant l'apprentissage (cosinus
≥ 0,999), et toute image de DDI liée à PAD-UFES-20 est retirée du test externe.

## Méthode (fixée avant calcul)

1. **Découpage de PAD-UFES-20 par patient**, quasi-doublons fusionnés avec les patients avant
   tout découpage (cosinus ≥ 0,999) : 70 % apprentissage, 15 % validation, 15 % test interne
   (`GroupShuffleSplit`, graine 0).
2. **Tête** : la sonde linéaire standard du projet (`fit_head`, 6 classes, 30 epochs, graine
   42), apprise sur la partie apprentissage seulement. Une seule tête, aucun réglage
   d'hyperparamètre.
3. **Score** : « cancer » ou « malin » = somme des probabilités BCC + SCC + MEL, comme pour la
   tête P dans le plan précédent.
4. **Seuil** : choisi sur la partie validation de PAD-UFES-20 pour une sensibilité de 0,90
   (`choose_threshold`, politique « sensitivity »), puis figé.
5. **Évaluation** :
   - test interne PAD-UFES-20 : AUROC cancer, sensibilité et spécificité au seuil figé ;
   - test externe DDI : AUROC malin contre bénin (toutes images et par phototype),
     sensibilité et spécificité au seuil figé ;
   - comparaison appariée sur DDI : tête photo − tête P, sur les mêmes images.
6. **IC à 95 %** par bootstrap (1 000 tirages, graine 42) : par patient sur PAD-UFES-20 ; par
   image fusionnée avec ses quasi-doublons sur DDI (pas d'identifiant patient, substitution
   validée le 30 novembre).

## Critères (fixés avant calcul)

- **Critère principal** (test externe DDI) : la tête photo est jugée **transférable aux
  photos cliniques** si la borne basse de l'IC de l'écart tête photo − tête P (AUROC malin)
  dépasse 0 **et** si son AUROC malin sur DDI atteint au moins 0,70.
- **Secondaires, descriptifs** : sensibilité et spécificité sur DDI au seuil choisi sur
  PAD-UFES-20 (le seuil tient-il hors du site ?) ; AUROC par phototype et écart V-VI − I-II
  (48 malins en V-VI : IC large, sans critère).
- Le test interne PAD-UFES-20 n'est pas un critère : il mesure la tête sur sa propre cohorte.

## Biais et limites déclarés à l'avance

- DDI a déjà été regardée avec la tête P le 30 novembre : ses résultats sont connus. Aucun
  choix de ce plan ne s'appuie sur eux, et DDI ne sert ni à apprendre ni à choisir le seuil.
- Les auteurs de PanDerm ont évalué leur modèle sur PAD-UFES-20 et sur DDI (vérifié dans
  l'article le 1er décembre) ; ni l'une ni l'autre ne fait partie du pré-entraînement.
- Les tâches ne sont pas identiques : PAD-UFES-20 compte 3 cancers (BCC, SCC, MEL), alors que
  la malignité de DDI couvre d'autres diagnostics (par exemple des lymphomes cutanés), absents
  de l'apprentissage. Ce décalage joue contre la tête photo ; il est déclaré, pas corrigé.
- PAD-UFES-20 a seulement 52 mélanomes : la tête apprendra surtout BCC et SCC.
- Photos de smartphone (Brésil) contre photos cliniques (États-Unis) : appareils, cadrages et
  populations différents. C'est voulu, pour un test externe, mais un échec ne dira pas
  laquelle de ces différences en est la cause.

## Conséquences prévues

- **Critère atteint** : rien n'est servi tout de suite. Une option « photo » de `predict.py`
  demanderait un second plan : décision du tuteur, seuil vérifié sur une autre base de photos
  et limites d'usage écrites. La tête est sauvegardée en local avec son contrat, non versionnée
  jusqu'à cette décision.
- **Critère non atteint** : l'usage reste limité à la dermoscopie ; la limite d'usage cite le
  résultat. Les pistes suivantes (tête apprise sur plusieurs bases de photos, données d'un
  partenaire) demanderont un nouveau plan.
- Dans les deux cas, aucune image ni étiquette de DDI n'est versionnée ; seuls des totaux
  sont publiés.

## Licences

- PAD-UFES-20 : CC BY 4.0 (citation).
- PanDerm : CC BY-NC-ND 4.0 ; la tête suit la même règle que la tête P (recherche non
  commerciale, aucun poids PanDerm copié ni modifié ; voir `docs/DROITS_DONNEES.md`).
- DDI : accord d'usage Stanford AIMI, recherche non commerciale.

## Prérequis et coût

- Validation du plan par le tuteur.
- Script écrit et commité avant la validation, lancé une seule fois après ; il refusera de
  réécrire son résultat.
- Calcul : quelques secondes (représentations déjà en cache, tête linéaire).
