# Plan : carte de lésions v1 ou v2, confirmation sur une base jamais lue (FDR26)

**Statut : validé le 11 décembre 2026, avant tout calcul** (brouillon du 10 décembre). L'idée
vient de la lecture d'un résultat (comparaison v1 hors critère du 9 décembre) : selon la règle
du 9 décembre, elle a été soumise avant tout calcul, même sur données publiques. Le script est
commité avant d'être lancé.

## Pourquoi

La v2 est servie depuis le 10 décembre ([plan v2](carte_lesions_v2.md)). La décision a été
prise après lecture du test : la non-régression au pixel sur TJDR était manquée de 0,003, et
l'argument principal était que la détection progresse sur DeepDRiD (v1 0,866 [0,844 ; 0,887],
v2 0,894 [0,874 ; 0,912], même score « maximum des cases »).

Cet argument a deux faiblesses :

1. la comparaison v1 a été **lue après coup**, hors critère ;
2. les deux intervalles se chevauchent et l'**écart apparié** v2 − v1 n'a jamais été calculé.

À l'inverse, la v1 localise un peu mieux (AUROC pixel TJDR 0,835 contre 0,821). Si le gain de
détection de la v2 ne se confirme pas ailleurs, la v1 avec un affichage absolu (plancher +
tête, comme la v2) serait le meilleur choix. Ce plan tranche la question sur une base jamais
utilisée pour la carte.

## Données

- **Test unique : FDR26** (Maroc, CC BY 4.0 et MIT), 2 999 images, 1 918 patients, grades
  d'experts. Jamais utilisée pour la carte (ni v1 ni v2). Déjà utilisée pour le **dépistage**
  le 7 décembre ([plan](fdr26.md)) : la tête de dépistage y est connue, la carte non. Même
  statut que DeepDRiD lors du test v2.
- **Plancher de la v1 (développement)** : 95e centile du score « maximum des cases » de la v1
  sur les 134 images saines d'IDRiD déjà utilisées pour la v2. La v1 n'a jamais appris ces
  images : pas besoin de plis. Même règle que le plancher de la v2 (0,4725). Calculé et écrit
  dans ce plan **avant** le test.
  **Calculé le 11 décembre, avant le test : 0,9500** (`results/carte_lesions_v1_plancher.json`).
- **Signal de la tête** : probabilités de la tête servie sur FDR26, déjà calculées le
  7 décembre (`results/confirmation_fdr26.npz`, `p_dr_screening`), au seuil servi (0,1238).
  Le script s'arrête si la tête, le checkpoint ou les seuils servis ont changé depuis.
- Aucune autre base n'est lue. DeepDRiD, TJDR, Messidor-2 et IDRiD (hors plancher v1) ne
  servent plus à comparer v1 et v2.

## Mesures

Score de l'image : probabilité maximale des cases de rétine (même définition qu'au test v2).
Grade ≥ 2 contre grade 0, bootstrap par patient (1 000 tirages, graine 42).

- **Principal : écart apparié d'AUROC v2 − v1** sur FDR26, avec son IC à 95 %.
- **Secondaire : AUROC de la v2 seule**, borne basse ≥ 0,80 (le critère de détection du test
  v2 se transpose-t-il à un 4e centre ?).
- **Descriptifs** (grades 0, 1 et ≥ 2) : part des images avec au moins une case colorée,
  pour l'affichage servi (v2, plancher 0,4725 + tête) et pour l'affichage v1 équivalent
  (plancher v1 + tête). Grade 1 contre 0 : AUROC v1 et v2, sans critère.

Passage unique, résultat dans `results/carte_lesions_v1_v2_fdr26.json`, jamais réécrit.

## Conséquences prévues (fixées avant calcul)

- **Borne basse de l'écart v2 − v1 > 0** : le gain de détection de la v2 est confirmé ; la
  v2 reste servie, et la décision du 9 décembre est appuyée par une base indépendante.
- **IC qui contient 0** : pas de différence démontrée en détection. La v1 localise un peu
  mieux : je propose au tuteur de choisir entre garder la v2 ou revenir à la v1 avec
  l'affichage absolu ; rien ne change dans `predict.py` avant sa décision.
- **Borne haute < 0** : la v1 détecte mieux sur FDR26. Je propose au tuteur de revenir à la
  v1 avec l'affichage absolu (plancher v1 + tête) ; rien ne change avant son accord.
- Le critère secondaire ne change pas la carte servie : il est rapporté dans la fiche du
  modèle et la note J90 (transposition à un 4e centre, atteinte ou non).

## Biais et limites déclarés

- FDR26 a servi au dépistage : la tête y est connue, ce qui ne touche que les descriptifs
  « plancher + tête », pas l'écart v2 − v1.
- Patients tous diabétiques, un seul service hospitalier ; 407 patients ont des stades
  différents entre images (bootstrap par patient, grade par image).
- Les planchers v1 et v2 viennent d'IDRiD et se transposent mal (33 % d'images saines de
  DeepDRiD au-dessus du plancher v2) : les descriptifs le mesureront aussi sur FDR26.
- Ce test ne mesure pas la localisation (FDR26 n'a pas de masques de lésions).

## Calcul

`scripts/carte_lesions_v1_v2_fdr26.py`, commité avec ce plan avant le calcul, sur le
processeur du PC : tokens de Green image par image (environ 3 h pour 3 000 images, d'après
les 2 000 images de DeepDRiD en 2 h), cache repris en cas d'arrêt. Les fonctions du test v2
(`image_score`, `retina_cells`, `auroc_ci`) sont réutilisées telles quelles.

## Résultat (passage unique du 11 décembre 2026)

Fichier : `results/carte_lesions_v1_v2_fdr26.json` (jamais réécrit). 2 999 images, 1 918 patients.

- **Principal, grade ≥ 2 contre 0** (1 794 et 504 images) : AUROC v1 0,851 [0,833 ; 0,870], v2
  0,870 [0,854 ; 0,887] ; **écart apparié v2 − v1 +0,019 [+0,009 ; +0,028]**. La borne basse est
  au-dessus de 0 : **le gain de la v2 est confirmé, elle reste servie** (conséquence prévue).
- **Secondaire** : borne basse de la v2 0,854 ≥ 0,80, **critère atteint**.
- **Descriptif, grade 1 contre 0** (701 et 504 images, sans critère) : v1 0,560 [0,526 ; 0,594],
  v2 0,507 [0,470 ; 0,541], écart −0,053 [−0,073 ; −0,031]. **La v2 ne distingue pas les stades
  légers des yeux sains, et fait moins bien que la v1.**
- **Images avec au moins une case colorée** :

| Stade | Images | v2, plancher seul | **v2, affichage servi (plancher et tête)** | v1, plancher 0,9500 et tête |
|---|---|---|---|---|
| 0 | 504 | 20,2 % | **7,9 %** | 4,0 % |
| 1 | 701 | 22,5 % | **12,1 %** | 8,1 % |
| ≥ 2 | 1 794 | 78,7 % | **69,1 %** | 58,2 % |

**Lecture.** Le gain est net mais petit, et ne vaut que pour les rétinopathies modérées ou plus.
Au Maroc, l'affichage servi colore moins d'images saines que sur DeepDRiD (7,9 % contre 25,6 %),
mais ne montre rien sur 31 % des rétinopathies modérées ou plus (10 % sur DeepDRiD) : 21 % à cause
du plancher, et 10 % de plus parce que la tête de dépistage est négative à son seuil servi. Une
planche sans couleur ne veut donc pas dire que l'œil est sain.
