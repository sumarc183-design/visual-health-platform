# Valeur commerciale du dépistage de la rétinopathie : où on en est

Note du 24 décembre 2026, pour décider de la suite. Elle reprend des résultats publiés tels quels ;
elle ne contient aucune mesure nouvelle.

## En une phrase

Le projet ne vend pas encore un dépistage meilleur que l'existant. Ce qui progresse : **le modèle
classique K1, à seuil fixé d'avance, réduit les fausses alertes de 18 à 25 %** face au dépistage
servi sur trois bases dont une jamais lue ; **sur une quatrième, du Paraguay, il en donne plus** (et
détecte mieux) : son seuil est à vérifier sur chaque site. **Une fois recalé sur place avec une
centaine d'images annotées, K1 y divise les fausses alertes par quatre** (3,2 contre 13,6 pour 100,
spécificité 0,935 à sensibilité 0,898 ; [seuil local](plans/k1_paraguay_seuil_local.md)). La spécificité reste en dessous de celle annoncée par
les produits autorisés, mesurée sur un autre critère.

## Ce qui a été mesuré

À sensibilité visée de 0,90, seuil fixé sur la validation EyePACS, « toute rétinopathie »
([plan et résultats](plans/k1_depistage.md)) :

| Base | Statut | Sensibilité, servi / K1 | Spécificité, servi / K1 | Fausses alertes pour 100, servi / K1 |
|---|---|---|---|---|
| MMRDR (Chine), 11 118 images | externe exposé | 0,910 / 0,962 | 0,512 / 0,632 | 28,9 / 21,8 |
| Jichi (Japon), 1 370 patients | externe exposé | 0,827 / 0,906 | 0,550 / 0,634 | 28,6 / 23,3 |
| SUSTech-SYSU (Chine), 1 219 images | externe indépendant | 0,978 / 0,993 | 0,777 / 0,827 | 11,6 / 8,9 |
| Paraguay, 1 437 images ([plan](plans/k1_paraguay.md)) | externe indépendant | 0,908 / 0,977 | 0,648 / 0,561 | **17,4 / 21,7** |

- **Le modèle de fondation adapté** (RETFound-Green, G) fait mieux que le dépistage servi, mais
  moins bien que K1 sur MMRDR (AUROC 0,906 contre 0,954 ; [plan et résultats](plans/adaptation_green.md)).
  Pour ce dépistage, le gain vient du réseau entièrement réentraîné, pas du modèle de fondation.
- **Les produits autorisés** annoncent une spécificité de 0,85 à 0,94 (IDx-DR, EyeArt, Medios,
  AEYE-DS ; [contexte](CONTEXTE.md)). Ce n'est pas une comparaison directe : leur critère est la
  rétinopathie **à adresser** (plus que légère), sur d'autres patients ; le nôtre est **toute**
  rétinopathie, plus difficile à séparer des yeux sains. Une étude indépendante trouve 0,689 pour
  IDx-DR.
- **Sur le critère des produits** (rétinopathie à adresser, seuil fixé d'avance sur EyePACS pour ce
  critère ; [plan et résultat](plans/k1_a_adresser.md), repère exploratoire) : K1 atteint le niveau
  publié sur **SUSTech-SYSU** (sensibilité 0,982, spécificité 0,921), pas sur MMRDR, Jichi ni le
  Paraguay (sensibilité 0,95 à 0,96, spécificité 0,70 à 0,77). Le dépistage servi n'y est sur aucune base.

## Et la peau

La tête peau servie (PanDerm figé) a été comparée au même type de modèle classique réentraîné
(KP1, ConvNeXt-Tiny, sur ISIC 2019), en dermoscopie :

| Base | Mélanomes | AUROC du mélanome, PanDerm / KP1 | Fausses alertes pour 100 non-mélanomes à sensibilité 0,90, PanDerm / KP1 |
|---|---:|---|---|
| DERM12345 (Turquie) ([plan](plans/valeur_ajoutee_peau.md)) | 400 | 0,947 / 0,929 | 13,8 / 22,3 (sans verdict) |
| 17 671 dermoscopies ISIC jamais lues ([plan](plans/valeur_ajoutee_peau_isic_inedit.md)) | 1 876 | 0,915 / 0,918 | 23,8 / 24,9 (écart −1,0 [−4,0 ; +1,9]) |

**Aucune valeur ajoutée démontrée** : l'avantage vu sur DERM12345 ne se retrouve pas sur une base
plus grande, jamais lue, avec un critère fixé d'avance. Le modèle de fondation est au niveau du
modèle classique pour le mélanome, pas au-dessus ; le classique classe mieux l'ensemble des classes
(sans verdict). Un argument de vente « plus précis grâce au modèle de fondation » n'est donc pas
soutenu, pour la peau comme pour la rétine.

## Ce qu'on peut proposer aujourd'hui

- **Une évaluation honnête sur les images d'un site** : plans fixés avant calcul, passage unique,
  intervalles de confiance, contrôle des doublons. C'est rare dans les offres du marché.
- **L'adaptation au site** : seuil et calibration vérifiés ou recalés sur place
  ([adapter à un site](ADAPTATION_SITE.md)). Au Paraguay, 50 à 100 images annotées suffisent pour que
  K1 passe de 21,7 à environ 3 fausses alertes pour 100, sans perdre en sensibilité : **le produit
  le plus crédible aujourd'hui est K1 plus un recalage du seuil par site**.
- **Un coût de calcul faible** : tout tourne sur un ordinateur sans carte graphique. Mesuré le
  24 décembre sur le PC du projet (processeur seul, lots de 16, 64 images de SUSTech-SYSU) : K1
  0,084 s par image, le dépistage servi 0,118 s, plus 0,07 s de préparation de l'image dans les deux
  cas. Passer à K1 ne coûte donc pas plus cher en calcul.
- **Plusieurs indications sur une même chaîne** (rétine, peau, glaucome en démonstration).

## Ce qui manque pour un produit de dépistage

| Manque | Ce qu'il faudrait | Effort |
|---|---|---|
| Comparaison sur le critère des produits | Fait le 24 décembre (repère) : au niveau sur une base sur trois ; à confirmer sur une base jamais lue, par patient | Données à trouver |
| Décision par patient sur base indépendante | Une base jamais lue avec identifiant patient | Données à trouver |
| Spécificité au niveau des produits | Plus de données d'apprentissage, ou réglage par site | Plusieurs semaines |
| Cadre réglementaire | Marquage CE en classe IIa au moins, étude clinique, système qualité | Plusieurs années, hors du projet |

## Décisions à prendre

1. **Servir K1 pour le dépistage de la rétinopathie**, à la place du dépistage actuel, avec un seuil
   vérifié sur chaque site (il ne se transpose pas partout, comme celui d'aujourd'hui) ; le modèle de
   fondation reste le socle de la carte de lésions, de la qualité et des autres indications.
2. **Servir aussi un seuil « à adresser »** pour K1, à côté du seuil « toute rétinopathie » : c'est
   avec lui que K1 approche les produits autorisés (accord nécessaire).
