# Visual Health : réponse aux demandes du 23 décembre 2026

Point du 24 décembre 2026. Chaque mesure a été fixée dans un plan commité avant le calcul, faite en
un seul passage et publiée telle quelle, y compris quand elle est défavorable.

## En bref

- **Adapter RETFound-Green ne suffit pas** : il fait mieux que le dépistage servi, mais moins bien
  qu'un modèle classique réentraîné sur les mêmes images.
- **Le modèle classique (K1) réduit nettement les faux positifs**, sur des bases indépendantes,
  à condition de recaler son seuil sur chaque site.
- **La valeur ajoutée du modèle de fondation n'est pas démontrée**, ni pour la rétine (le classique
  fait mieux) ni pour la peau (égalité sur DERM12345, puis sur 17 671 dermoscopies jamais lues, sans
  avantage de PanDerm sur les fausses alertes). Elle reste
  dans la modularité (plusieurs indications sur une même chaîne) et la qualité de l'évaluation.
- **Proposition** : servir K1 pour le dépistage de la rétinopathie, avec un seuil recalé par site.

## 1. Adaptation directe de RETFound-Green

J'ai réentraîné tous les poids de RETFound-Green (G), avec les mêmes images que le dépistage servi
(V) et la même recette que le modèle classique (K1).

- Sur cinq bases déjà lues, G gagne +0,035 d'AUROC sur V : l'étape suivante était autorisée.
- Sur MMRDR (Chine, 11 118 images, jamais lue) : AUROC 0,906 pour G, 0,866 pour V, **0,954 pour
  K1**. G réduit les fausses alertes d'environ un quart, sous le seuil fixé d'avance (+0,095 de
  spécificité au lieu de +0,10). Les deux critères ne sont pas atteints : V reste servi.

[Plan et résultats](plans/adaptation_green.md)

## 2. Réduction des faux positifs

J'ai mesuré K1 comme un vrai dépistage, avec un seuil fixé d'avance sur EyePACS, comme pour V.

| Base | Statut | Fausses alertes pour 100, V → K1 | Sensibilité, V → K1 |
|---|---|---|---|
| MMRDR (Chine) | déjà lue | 28,9 → 21,8 | 0,910 → 0,962 |
| Jichi (Japon) | déjà lue | 28,6 → 23,3 | 0,827 → 0,906 |
| SUSTech-SYSU (Chine) | jamais lue | 11,6 → 8,9 | 0,978 → 0,993 |
| Paraguay | jamais lue | **17,4 → 21,7** | 0,908 → 0,977 |

Sur trois bases sur quatre, K1 détecte plus et alerte moins. Au Paraguay, il détecte nettement
mieux mais alerte plus : son seuil ne se transpose pas, comme celui de V. **Une fois le seuil
recalé sur place avec une centaine d'images annotées, K1 y fait 3,2 fausses alertes pour 100
contre 13,6 pour V, à sensibilité égale** (0,898 et 0,884).

[K1 comme dépistage](plans/k1_depistage.md), [Paraguay](plans/k1_paraguay.md),
[seuil recalé](plans/k1_paraguay_seuil_local.md)

## 3. Valeur ajoutée face aux modèles classiques

- **Rétine : non démontrée.** Le modèle classique fait mieux que RETFound-Green figé sur les quatre
  bases indépendantes (au Paraguay, une fois le seuil recalé), et mieux que RETFound-Green adapté
  sur MMRDR, la seule base où ce dernier a été mesuré.
- **Face aux produits autorisés** (IDx-DR, EyeArt, Medios), sur leur critère (rétinopathie à
  adresser) : K1 atteint leur niveau publié sur SUSTech-SYSU (sensibilité 0,982, spécificité
  0,921), pas sur les trois autres bases (spécificité 0,70 à 0,77). Ce n'est pas une comparaison
  directe : les patients ne sont pas les mêmes.
- **Peau : non démontrée non plus, mais pas d'infériorité.** Sur DERM12345 (Turquie, 400 mélanomes),
  PanDerm figé fait 0,947 d'AUROC du mélanome, le modèle classique réentraîné 0,929 : écart +0,017
  [−0,007 ; +0,043], non démontré. À sensibilité 0,90, PanDerm donne moins de fausses alertes (13,8
  contre 22,3 pour 100 lésions non mélaniques, sans verdict) ([plan et résultat](plans/valeur_ajoutee_peau.md)).
- **Peau, démonstration sur une base jamais lue : non démontrée.** Pour le démontrer, j'ai pris
  17 671 dermoscopies ISIC jamais lues (1 876 mélanomes), avec un critère fixé d'avance : moins de
  fausses alertes à sensibilité égale. Résultat : 23,8 contre 24,9 pour 100 non-mélanomes, écart
  −1,0 [−4,0 ; +1,9] ; AUROC du mélanome 0,915 contre 0,918. L'avantage vu sur DERM12345 ne se
  retrouve pas, et le modèle classique classe mieux l'ensemble des classes (sans verdict). Le modèle
  de fondation est au niveau du modèle classique, pas au-dessus
  ([plan et résultat](plans/valeur_ajoutee_peau_isic_inedit.md)).

[À adresser](plans/k1_a_adresser.md), [valeur commerciale](VALEUR_COMMERCIALE.md)

## 4. Validation indépendante sur une base préservée

BRSET étant payante, je l'ai remplacée par des bases publiques jamais utilisées dans le projet :
MMRDR (Chine), SUSTech-SYSU (Chine) et une base du Paraguay. Chaque remplacement a été écrit dans
le plan avant toute lecture, et aucune image de ces bases n'a servi à régler un modèle avant sa
mesure. Limite : aucune ne donne d'identifiant patient, la mesure est donc faite par image.

## Décisions à prendre

1. **Servir K1** pour le dépistage de la rétinopathie à la place de V, avec un **recalage du seuil
   sur chaque site** (une centaine d'images annotées). RETFound-Green reste le socle de la carte de
   lésions, de la qualité d'image et des autres indications.
2. **Ajouter un seuil « à adresser »** à côté du seuil « toute rétinopathie », pour se rapprocher
   du critère des produits autorisés.
3. **Positionnement commercial** : proposer K1 avec un service d'adaptation au site, plutôt qu'un
   modèle de fondation présenté comme plus précis.

## Prêt pour les décisions (28 décembre)

Rien de ce qui suit n'est encore servi : chaque élément attend la décision correspondante.

- **Décision 1, K1 avec un seuil recalé par site.** K1 est découpé comme les autres modèles servis
  (corps figé, dernière couche suivie par Git, seuil 0,045 lié à elle) et redonne exactement ses
  scores publiés sur cinq bases. Le seuil propre au site est préparé et sera ajouté au code avec la
  décision : `scripts/recaler_site.py` le fixe sur au moins 100 images annotées du site
  (sensibilité 0,90, la règle mesurée au Paraguay), puis `predict.py` et la démo l'appliquent.
  Aujourd'hui, seule la probabilité affichée peut être recalée.
- **Décision 2, seuil « à adresser ».** Le seuil de K1 déjà mesuré (0,129) est prêt à être affiché
  à côté du seuil « toute rétinopathie », sans nouveau réglage.
- **Décision par patient avec K1 : critères du plan atteints** (calcul unique du 28 décembre,
  [plan et résultat](plans/k1_par_patient.md)). Sur DeepDRiD, la règle B relève la spécificité de
  +0,184 [+0,131 ; +0,248] par rapport à la règle A, avec une sensibilité de 0,985
  [0,971 ; 0,997] ; Messidor-2 va dans le même sens. Face à V, K1 est plus sensible mais moins
  spécifique sur DeepDRiD (0,319 contre 0,577) : le recalage par site reste conseillé. La
  décision par patient sera servie avec K1 au passage. DeepDRiD et Messidor-2 ont déjà servi :
  ce n'est pas une validation indépendante.
- **Validation par patient sur une base jamais lue** : toujours pas de base publique avec
  identifiants patient utilisable dans un produit ; la mesure indépendante reste par image.
