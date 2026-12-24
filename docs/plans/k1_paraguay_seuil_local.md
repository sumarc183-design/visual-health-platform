# Plan : seuil recalé sur place au Paraguay, K1 contre le dépistage servi

**Statut : plan du 24 décembre 2026, écrit et commité avant le calcul ; adaptation locale.** Suite
du [résultat du Paraguay](k1_paraguay.md) : à seuil fixé sur EyePACS, K1 y détecte mieux que le
dépistage servi (V) mais donne plus de fausses alertes. Les seuils ne se transposent pas d'un site
à l'autre ; la procédure prévue est de recaler le seuil sur place ([adapter à un site](../ADAPTATION_SITE.md),
méthode de [FDR26](adaptation_fdr26.md)). **Question : une fois le seuil de chacun recalé sur des
images du site, avec la même méthode, K1 donne-t-il moins de fausses alertes que V ?**

La base a déjà été lue le 24 décembre (scores de V et K1, stades) : le statut est « adaptation
locale », pas « externe indépendant ».

## Méthode, fixée maintenant

- **Moitiés** : les 1 437 images coupées en deux moitiés « réglage » et « test », stratifiées par
  stade (`train_test_split`, graine 42). Pas d'identifiant patient : coupe par image ; deux images
  d'un même patient peuvent tomber dans des moitiés différentes, ce qui ne sert qu'au choix du seuil.
- **Seuil de chaque modèle** : sensibilité « toute rétinopathie » d'au moins 0,90 sur la moitié
  « réglage » (`choose_threshold`, politique « sensitivity »), même méthode pour V et K1.
- **Mesure sur la moitié « test »** : sensibilité, spécificité, fausses alertes et cas ratés pour
  100 images ; IC à 95 % par bootstrap apparié sur les images (1 000 tirages, graine 42).
- **Critères** : borne basse de la sensibilité de K1 ≥ 0,80 ; fausses alertes K1 − V, borne haute
  < 0.
- **Combien d'images annotées** : seuil choisi sur 50, 100 et 200 images tirées de la moitié
  « réglage » (200 tirages chacun, graine 42) ; pour chaque taille et chaque modèle, médiane des
  fausses alertes et de la sensibilité sur la moitié « test », et part des tirages où la
  sensibilité « test » est d'au moins 0,85.

| Résultat | Ce qu'on pourra écrire |
|---|---|
| Les deux critères atteints | « au Paraguay, une fois le seuil recalé sur place, K1 donne moins de fausses alertes que le dépistage servi » |
| Fausses alertes non réduites | « au Paraguay, même recalé sur place, K1 ne réduit pas les fausses alertes » |

## Ce que ce plan ne montrera pas

- Une seule base, déjà lue ; coupe par image.
- Le recalage demande des images annotées du site : c'est un service d'adaptation, pas un produit
  prêt à l'emploi.

## Exécution

1. Commit de ce plan.
2. Script et tests, commités avant le calcul.
3. Passage unique sur le PC, publié tel quel.

## Résultat (passage unique du 24 décembre 2026, adaptation locale)

Lancé une seule fois, sur `2674217` (dépôt propre). Fichier : `results/k1_paraguay_seuil_local.json`.
Moitié « réglage » : 718 images ; moitié « test » : 719 images, dont 363 avec une rétinopathie.
Seuils recalés : V 0,142, K1 0,390 (contre 0,124 et 0,045 fixés sur EyePACS).

| Modèle | Sensibilité [IC 95 %] | Spécificité [IC 95 %] | Fausses alertes pour 100 | Cas ratés pour 100 |
|---|---|---|---:|---:|
| V | 0,884 [0,850 ; 0,917] | 0,725 [0,680 ; 0,766] | 13,6 | 5,8 |
| **K1** | **0,898** [0,866 ; 0,925] | **0,935** [0,909 ; 0,959] | **3,2** | 5,1 |

- **Les deux critères sont atteints** : borne basse de la sensibilité de K1 à 0,866 ; fausses
  alertes K1 − V = −10,4 [−12,9 ; −8,1] pour 100 images. Ligne du tableau : « au Paraguay, une fois
  le seuil recalé sur place, K1 donne moins de fausses alertes que le dépistage servi ». (Le texte du
  verdict enregistré est celui, générique, du plan K1 : lire celui-ci.)
- **Combien d'images annotées** (médianes sur 200 tirages, moitié « test ») : avec 50 images, K1
  2,6 fausses alertes pour 100 contre 13,2 pour V (sensibilité 0,890 et 0,879) ; avec 100 images,
  3,2 contre 13,6 ; avec 200, idem. Part des tirages à sensibilité ≥ 0,85 : K1 72 %, 85 % et 90 %,
  V 66 %, 77 % et 88 %.
- **Lecture** : le seuil fixé sur EyePACS est trop bas pour K1 sur ce site ; recalé avec une
  centaine d'images annotées, K1 garde la sensibilité et divise les fausses alertes par quatre.
  Statut adaptation locale : base déjà lue, une seule base.
