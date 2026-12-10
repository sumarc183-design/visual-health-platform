# Plan : seconde carte de `--explain`, version 2 (apprise aussi sur des rétines saines)

**Statut : proposé et validé par le tuteur le 9 décembre 2026, avant tout calcul.** C'est un
changement de méthode décidé après lecture d'un résultat ([images saines](carte_lesions_images_saines.md)) :
selon la règle du 9 décembre, il lui a été soumis avant tout calcul, même sur données publiques.

## Pourquoi

La carte servie (`heads/lesions_green_cells.pt`) a été apprise sur 54 images d'IDRiD, **toutes
malades**. Elle n'a jamais vu de rétine saine. Sur Messidor-2 (9 décembre), son score ne
sépare pas assez images saines et rétinopathies modérées ou plus (AUROC 0,813 [0,784 ; 0,839],
critère ≥ 0,80 non atteint), et une image saine sur deux a au moins une case à 0,5 ou plus. De
plus, la planche met toujours 5 % de l'image en cyan, quelle que soit l'image.

Deux changements, mesurés séparément :

1. **Carte v2** : même méthode (régression logistique par case sur les tokens de Green, grille
   28 × 28), apprise sur les 54 images malades **et** sur des images sans rétinopathie, avec
   un masque vide.
2. **Affichage absolu** : la planche ne colore que les cases au-dessus d'un plancher fixé sur
   les données de développement, et seulement si la tête de dépistage signale l'image. Sinon,
   elle l'écrit (« aucune zone au-dessus du plancher »).

## Données

- **Développement (réglage et choix)** : IDRiD seulement.
  - 54 images de segmentation d'apprentissage (lésions annotées au pixel) ;
  - images de grade 0 du jeu de *grading* d'apprentissage d'IDRiD (134 images, masque vide).
    Images presque identiques à une image de segmentation (cosinus des tokens moyens ≥ 0,999)
    retirées avant tout réglage.
- **Test unique de la détection** : **DeepDRiD** (photos classiques, Chine), grades d'experts,
  jamais utilisée pour la carte. Grade 0 contre grade ≥ 2 ; bootstrap par patient.
- **Contrôle de la localisation** (non-régression) : **TJDR test** (104 images avec lésions),
  déjà lue pour la carte v1 le 4 décembre : contrôle déclaré comme tel, pas une base aveugle.
- **Messidor-2** n'est plus utilisée pour la carte : elle a été lue le 9 décembre.

## Réglage (développement, IDRiD seulement)

Validation croisée en 5 plis par image sur IDRiD (malades et saines mélangées) :

- nombre d'images saines ajoutées : 0 (v1), 50, 134 ;
- poids des cases saines : 1, ou équilibré (les images saines pèsent ensemble autant que les
  images malades de l'apprentissage).

Plis : 5 plis sur les 54 images malades et 5 plis sur les images saines (graine 42). Les images
de grade ≥ 2 du *grading* d'apprentissage d'IDRiD (259, jamais apprises) servent de positifs
pour l'AUROC image : chacune est notée par les 5 modèles de plis, score moyen. Avec 50 images
saines, au plus 50 sont tirées dans les plis d'apprentissage.

Choix : la variante dont la borne basse de l'AUROC image (grade ≥ 2 contre grade 0, plis
retenus) est la plus haute, à condition que l'AUROC au pixel sur les lésions (plis retenus) ne
perde pas plus de 0,02 par rapport à la v1. Score de l'image : probabilité maximale des cases
de rétine (fixé ici, avant le test). **Plancher** : 95e centile du score des images saines
d'IDRiD (plis retenus), soit environ 5 % d'images saines avec au moins une case colorée.

Variante, empreinte et plancher sont écrits dans ce plan et commités **avant** le test.

## Variante figée (9 décembre, avant le test)

Réglage exécuté par `scripts/carte_lesions_v2.py selection` (commité avant calcul). Le script
écarte des positifs les images du *grading* quasi identiques (cosinus ≥ 0,999) à une image de
segmentation : 59 retirées, il reste **200 positifs** au lieu des 259 annoncés plus haut. Cette
règle figurait dans le script commité ; seul le nombre du plan était faux. 134 images saines.

| Images saines | Poids | AUROC pixel (plis retenus) | AUROC image grade ≥ 2 contre 0 |
|---|---|---|---|
| 0 (v1) | 1 | 0,840 [0,819 ; 0,858] | 0,949 [0,926 ; 0,967] |
| 50 | 1 | 0,835 [0,815 ; 0,855] | 0,980 [0,967 ; 0,990] |
| 50 | équilibré | 0,836 [0,815 ; 0,855] | 0,980 [0,967 ; 0,989] |
| 134 | équilibré | 0,835 [0,814 ; 0,854] | 0,980 [0,968 ; 0,990] |
| **134** | **1** | 0,834 [0,813 ; 0,853] | **0,981 [0,969 ; 0,990]** |

- **Variante retenue** : 134 images saines, poids 1 (meilleure borne basse ; perte au pixel
  0,006, sous la limite de 0,02). Les quatre variantes avec images saines sont très proches.
- **Plancher** : 0,4725 (95e centile des images saines, plis retenus).
- **Modèle v2** : `heads/lesions_green_cells_v2.pt`, sha256
  `d75e4e519033a752666561c1dbac2aa8fe3b7ebd275ac5badc2b9c3088dbf228`.
- Ces chiffres sont du **développement** sur un seul centre (IDRiD), optimistes par
  construction : seul le test DeepDRiD compte pour le critère.

## Critères (fixés avant calcul)

- **Principal 1, détection** (DeepDRiD) : AUROC du score de l'image, grade ≥ 2 contre grade 0,
  borne basse de l'IC à 95 % ≥ 0,80.
- **Principal 2, localisation** (TJDR, non-régression) : écart apparié d'AUROC au pixel
  « v2 − v1 », borne basse ≥ −0,02.
- Descriptifs (DeepDRiD) : part des images de grade 0 sans aucune case colorée, avec le
  plancher seul et avec plancher + signal de la tête ; part des images de grade ≥ 2 avec au
  moins une case colorée ; grade 1 à part.
- IC à 95 % par bootstrap (patients pour DeepDRiD, images pour TJDR ; 1 000 tirages, graine 42).
  Passage unique, résultats jamais réécrits.

## Conséquences prévues

- **Les deux critères atteints** : je propose au tuteur de servir la v2 avec l'affichage
  absolu ; rien ne change dans `predict.py` avant son accord.
- **Détection atteinte, localisation non** : la v2 n'est pas servie ; l'affichage absolu seul
  peut être proposé sur la v1, avec une nouvelle mesure.
- **Détection non atteinte** : la carte reste un outil de localisation sur image déjà jugée
  malade ; la limite est déjà écrite.

## Biais et limites déclarés

- Réglage sur un seul centre (IDRiD) ; le grade 0 n'exclut pas d'autres anomalies.
- TJDR a déjà servi pour la v1 : la non-régression n'y est pas une confirmation aveugle.
- La tête de dépistage a une spécificité basse (0,41 à 0,48 par image) : le signal de la tête
  seul laisserait la carte sur environ une image saine sur deux, d'où le plancher.
- DeepDRiD a déjà servi au dépistage (score de la tête), jamais à la carte.

## Résultat (passage unique du 9 décembre)

Fichier : `results/carte_lesions_v2_test.json` (jamais réécrit).

- **Principal 1, détection (DeepDRiD, 2 000 images, 864 de grade ≥ 2, 914 de grade 0)** :
  AUROC v2 **0,894 [0,874 ; 0,912]**, borne basse ≥ 0,80 : **critère atteint**.
- **Principal 2, localisation (TJDR, 104 images)** : AUROC pixel v1 0,835, v2 0,821 ; écart
  apparié **−0,014 [−0,023 ; −0,005]**, borne basse sous −0,02 : **critère non atteint**.
- Descriptifs (DeepDRiD, plancher seul) : cases colorées sur 33 % des images de grade 0 (au lieu
  d'environ 5 % visés sur IDRiD : le plancher ne se transpose pas d'un centre à l'autre), 50 %
  de grade 1, 91 % de grade ≥ 2. Grade 1 contre 0 : AUROC v2 0,597, v1 0,638.
- Comparaison calculée par le script, hors critère : la v1 avec le même score (maximum des
  cases) obtient 0,866 [0,844 ; 0,887] sur DeepDRiD.
- **Erreur dans un descriptif** : la part « plancher + signal de la tête » est fausse. Le script
  teste `any(decision)` alors que la décision est le texte « positif » ou « négatif », toujours
  vrai : la tête est comptée positive sur les 2 000 images. Les deux critères n'en dépendent pas.
  La correction sera faite par un petit script commité avant calcul, sans réécrire ce fichier.

**Conséquence prévue appliquée** (détection atteinte, localisation non) : la v2 n'est pas
servie, `predict.py` ne change pas. L'affichage absolu sur la v1 ne peut être proposé qu'avec
une nouvelle mesure ; la comparaison v1 ci-dessus est lue après coup et reste exploratoire,
elle sera soumise au tuteur avant toute conclusion.

## Décision après lecture (9 décembre au soir)

La non-régression sur TJDR est manquée de 0,003 (borne basse −0,023 pour une limite de −0,02).
Servir la v2 malgré tout est une décision prise **après lecture du résultat** : elle a été
soumise au tuteur, qui l'a acceptée parce que la perte au pixel est très faible (0,835 → 0,821)
et que la détection progresse (0,866 → 0,894 sur DeepDRiD, comparaison v1 hors critère). La v2
est servie à partir du 10 décembre avec l'affichage du plan (plancher 0,4725, tête positive).
La conséquence prévue plus haut pour ce cas (« la v2 n'est pas servie ») est donc remplacée par
cette décision, déclarée comme telle. Le plancher reste mal transposé (33 % des images saines de
DeepDRiD avec une case au-dessus, 26 % avec l'affichage servi, voir la correction ci-dessous).

## Correction du descriptif « plancher + tête » (plan du 10 décembre, avant calcul)

Le descriptif « part des images avec au moins une case colorée, plancher + signal de la tête »
de `results/carte_lesions_v2_test.json` est faux : la tête y est comptée positive sur les
2 000 images. Ce fichier n'est pas réécrit. Le descriptif est recalculé à part par
`scripts/carte_lesions_v2_correction.py`, commité avant le calcul :

- cases colorées : celles déjà enregistrées pendant le test (`embeddings/deepdrid_lesion_cells_v2.npz`) ;
- décision de la tête : probabilités de la tête servie sur DeepDRiD, déjà calculées le
  30 novembre (`results/confirmation_deepdrid.npz`), au seuil de la politique servie
  (« sensibilité », 0,1238) ; le script s'arrête si la tête, le checkpoint ou les seuils servis
  ont changé depuis, ou si les effectifs par grade diffèrent de ceux du test ;
- sortie : part de têtes positives et part d'images colorées (plancher seul, plancher + tête)
  pour les grades 0, 1 et ≥ 2, dans `results/carte_lesions_v2_correction.json`.

Descriptif seulement : aucun critère, aucune décision n'en dépend. Il dira combien d'images
saines de DeepDRiD l'utilisateur voit réellement colorées avec l'affichage servi.

### Résultat de la correction (10 décembre, passage unique)

Fichier : `results/carte_lesions_v2_correction.json`. Tête servie identique à celle du
30 novembre (empreintes vérifiées), seuil 0,1238, effectifs identiques à ceux du test.

| DeepDRiD | Images | Tête positive | Case colorée, plancher seul | **Case colorée, affichage servi** |
|---|---|---|---|---|
| Grade 0 | 914 | 52,6 % | 32,8 % | **25,6 %** |
| Grade 1 | 222 | 80,6 % | 50,5 % | **47,3 %** |
| Grade ≥ 2 | 864 | 98,1 % | 91,1 % | **90,2 %** |

Avec l'affichage servi, une image saine sur quatre montre au moins une case colorée (contre
toutes avec la v1, qui colore toujours 5 % de l'image), et neuf rétinopathies modérées ou plus
sur dix. Descriptif seulement, aucune décision n'en dépend. La valeur « plancher + tête » de
`results/carte_lesions_v2_test.json` (identique au plancher seul) est fausse et remplacée par
celle-ci.
