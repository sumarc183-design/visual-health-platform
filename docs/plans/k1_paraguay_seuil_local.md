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
