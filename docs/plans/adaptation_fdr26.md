# Plan : adapter le seuil du dépistage à un nouveau site (FDR26)

**Statut : proposé et validé par le tuteur le 7 décembre 2026, avant tout calcul.** Suite de
la [validation externe sur FDR26](fdr26.md).

## Pourquoi

Sur FDR26 (Maroc), le seuil servi par `predict.py --dr-screening`, choisi sur EyePACS, ne
tient pas : sensibilité 0,621 [0,598 ; 0,644] au lieu d'au moins 0,80, alors que le modèle
classe correctement les images (AUROC « à adresser » 0,848). Question : un site peut-il
retrouver la sensibilité visée en choisissant le seuil sur une partie de ses propres images,
sans rien réapprendre ? Et combien d'images annotées lui faut-il ? C'est la procédure que
décrit [ADAPTATION_SITE.md](../ADAPTATION_SITE.md), jamais encore mesurée.

## Ce qui est déjà connu (déclaré)

Le passage unique du 7 décembre a été lu : sensibilité et spécificité sur les 2 999 images au
seuil servi. Ni le modèle, ni la tête ne changent ici ; seul le seuil est choisi, et
uniquement sur la moitié « réglage ». La moitié « test » n'a jamais servi à choisir quoi que
ce soit. Les scores sont ceux du passage unique (`results/confirmation_fdr26.npz`), sans
nouveau calcul d'embedding.

## Méthode (fixée avant calcul)

- **Découpage par patient**, 50/50, stratifié par stade maximal du patient, graine 42 :
  moitié « réglage » et moitié « test » (environ 960 patients et 1 500 images chacune). Les
  images d'un même patient restent du même côté.
- **Règle de choix du seuil** : la même que pour le seuil servi : le plus grand seuil qui
  donne une sensibilité « toute rétinopathie » (stade ≥ 1) d'au moins 0,90 sur la moitié
  « réglage », par image.
- **Mesure sur la moitié « test »** : sensibilité, spécificité, sensibilité « à adresser »
  (stade ≥ 2), au seuil adapté et au seuil servi (appariées, mêmes images). IC à 95 % par
  bootstrap sur les patients (1 000 tirages, graine 42).

## Critères

- **Principal** : au seuil adapté, borne basse de la sensibilité sur la moitié « test »
  ≥ 0,80 (le critère des quatre bases externes).
- **Secondaire** : spécificité rapportée, sans critère (prévalence enrichie : 17 % d'images
  sans rétinopathie).
- **Descriptif, combien d'images faut-il ?** Seuil choisi sur un sous-échantillon de la
  moitié « réglage » (50, 100, 200 et 400 patients, 200 tirages chacun, graine 42) ; pour
  chaque taille : sensibilité médiane sur la moitié « test » et part des tirages dont la
  sensibilité dépasse 0,80.

## Conséquences prévues

- **Critère atteint** : `docs/ADAPTATION_SITE.md` donne la procédure mesurée et l'effectif
  minimal observé ; README, fiche partenaires et note J90 citent le résultat. Le seuil servi
  par `predict.py` **ne change pas** : le seuil adapté vaut pour FDR26 seulement et n'est pas
  distribué comme seuil par défaut.
- **Non atteint** : le recalage du seuil seul ne suffit pas sur ce site ; limite écrite dans
  les mêmes documents ; une adaptation de la tête demanderait un autre plan.

## Biais et limites déclarés

- Un seul site, prévalence enrichie : la spécificité ne se transpose pas à un dépistage réel.
- Le résultat global au seuil servi était connu avant ce plan.
- Choisir le seuil par image (comme le seuil servi), pas par patient : pas de latéralité dans
  FDR26, donc pas de décision à deux yeux.
- Passage unique : le rapport `results/adaptation_fdr26.json` n'est jamais réécrit.

## Résultat (passage unique du 7 décembre 2026)

`scripts/adaptation_fdr26.py`, rapport `results/adaptation_fdr26.json`. Moitié « réglage » :
959 patients (1 486 images) ; moitié « test » : 959 patients (1 513 images).

| Moitié « test » | Seuil adapté (0,041) | Seuil servi (0,124) |
|---|---|---|
| **Sensibilité « toute rétinopathie »** | **0,874 [0,853 ; 0,895]** | 0,621 [0,588 ; 0,651] |
| Spécificité | 0,369 [0,303 ; 0,436] | 0,828 [0,774 ; 0,876] |
| Sensibilité « à adresser » | 0,933 | 0,757 |

**Critère atteint** : borne basse 0,853 ≥ 0,80. Le prix est le même compromis que sur les
autres bases : la spécificité redescend à 0,37 (0,41 à 0,48 ailleurs).

**Combien de patients annotés faut-il ?** Seuil choisi sur un sous-échantillon de la moitié
« réglage », 200 tirages :

| Patients annotés | Sensibilité médiane sur « test » | Tirages ≥ 0,80 |
|---|---|---|
| 50 | 0,866 | 95,5 % |
| 100 | 0,863 | 99 % |
| 200 | 0,875 | 100 % |
| 400 | 0,872 | 100 % |

Lecture : sur ce site, une centaine de patients annotés suffit à recaler le seuil de façon
fiable. Le seuil servi par `predict.py` ne change pas ; le seuil adapté vaut pour FDR26.
