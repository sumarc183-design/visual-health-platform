# Valeur commerciale du dépistage de la rétinopathie : où on en est

**31 décembre 2026 · Proposition de recherche.** La prestation envisageable est une
[évaluation rétrospective sur site](PILOTE_K1.md), au seuil recommandé : elle chiffre les cas
manqués et la charge de relecture. Le projet n’a démontré ni une diminution générale de la charge de lecture ni une
aptitude à orienter des patients.

## Le compromis observé

À seuil fixé, K1 améliore les deux mesures sur trois bases sur quatre face au modèle de
référence V (Green figé, servi jusqu'au 29 décembre). Au Paraguay, il détecte davantage
de cas et génère davantage de fausses alertes.

En gardant **K1 et les 719 mêmes images** après réglage sur 718 autres, on mesure l’effet
du changement de seuil. Le seuil local évite 137 fausses alertes et laisse passer 31 cas
supplémentaires sur cet échantillon. La sensibilité baisse de 8,54 points
(IC à 95 % de −11,60 à −5,88). [Résultat apparié](../results/k1_paraguay_apparie.json).
La base avait déjà été examinée. L’absence d’identifiant patient limite le calcul à l’image.

La comparaison de **deux modèles recalés** répond à une autre question. Sur ces 719 images,
V donne 13,6 fausses alertes pour 100 et K1 en donne 3,2, avec des sensibilités respectives de
0,884 et 0,898. [Plan de recalage](plans/k1_paraguay_seuil_local.md).

## Ce qui a été mesuré

À sensibilité visée de 0,90, seuil fixé sur la validation EyePACS, « toute rétinopathie »
([plan et résultats](plans/k1_depistage.md)) :

| Base | Statut | Sensibilité, V / K1 | Spécificité, V / K1 | Fausses alertes pour 100, V / K1 |
|---|---|---|---|---|
| MMRDR (Chine), 11 118 images | externe exposé | 0,910 / 0,962 | 0,512 / 0,632 | 28,9 / 21,8 |
| Jichi (Japon), 1 370 patients | externe exposé | 0,827 / 0,906 | 0,550 / 0,634 | 28,6 / 23,3 |
| SUSTech-SYSU (Chine), 1 219 images | externe indépendant | 0,978 / 0,993 | 0,777 / 0,827 | 11,6 / 8,9 |
| Paraguay, 1 437 images ([plan](plans/k1_paraguay.md)) | externe indépendant | 0,908 / 0,977 | 0,648 / 0,561 | **17,4 / 21,7** |

- **Le modèle de fondation adapté** (RETFound-Green, G) fait mieux que V, mais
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
  Paraguay (sensibilité 0,95 à 0,96, spécificité 0,70 à 0,77). V n'y est sur aucune base.

## Et la peau

La tête peau servie (PanDerm figé) a été comparée au même type de modèle classique réentraîné
(KP1, ConvNeXt-Tiny, sur ISIC 2019), en dermoscopie :

| Base | Mélanomes | AUROC du mélanome, PanDerm / KP1 | Fausses alertes pour 100 non-mélanomes à sensibilité 0,90, PanDerm / KP1 |
|---|---:|---|---|
| DERM12345 (Turquie) ([plan](plans/valeur_ajoutee_peau.md)) | 400 | 0,947 / 0,929 | 13,8 / 22,3 (sans verdict) |
| 17 671 dermoscopies ISIC jamais lues ([plan](plans/valeur_ajoutee_peau_isic_inedit.md)) | 1 876 | 0,915 / 0,918 | 23,8 / 24,9 (écart −1,0 [−4,0 ; +1,9]) |

**Aucune valeur ajoutée démontrée** : l'avantage vu sur DERM12345 ne se retrouve pas sur une base
plus grande, jamais lue, avec un critère fixé d'avance. L’équivalence reste également à démontrer. Le modèle classique classe mieux l’ensemble des classes
(sans verdict). Un argument de vente « plus précis grâce au modèle de fondation » n'est donc pas
soutenu, pour la peau comme pour la rétine.

## Ce qu'on peut proposer aujourd'hui

- **Une évaluation honnête sur les images d'un site** : plans fixés avant calcul, passage unique,
  intervalles de confiance, contrôle des doublons.
- **Un seuil réglé pour manquer peu de cas** : à seuil fixé d'avance, K1 repère 90,6 % à 99,3 %
  des cas sur les quatre bases, avec 8,9 à 23,3 fausses alertes pour 100.
- **En option, une étude du seuil local**, à la demande du centre, avec validation sur des
  patients distincts. Elle n'est pas recommandée : elle réduit les fausses alertes en manquant
  plus de cas. Avec 100 images
  de réglage, seuls 84,5 % des tirages au Paraguay atteignent une sensibilité de 0,85.
  Le nombre d’images requis dépend du site et de la précision visée.
- **Un coût de calcul faible** : tout tourne sur un ordinateur sans carte graphique. Mesuré le
  24 décembre sur le PC du projet (processeur seul, lots de 16, 64 images de SUSTech-SYSU) : K1
  0,084 s par image, V 0,118 s, plus 0,07 s de préparation de l'image dans les deux
  cas. Ces durées par lot excluent le chargement,
  le contrôle de modalité et le rendu de la démo. Le 29 décembre, à machine libre, la démo K1
  a demandé 1,7 s en médiane par image (2,5 s avec la carte) ; la première analyse, qui charge les
  modèles, passe de 17 s à 1,8 s avec `--precharger` ([mesures](guide/installation.md#poste-mesuré--temps-et-mémoire)).
  Dans la page, de l'envoi de l'image à l'affichage, il faut compter 4 à 7 s (31 décembre).
- **Plusieurs indications sur une même chaîne** (rétine, peau, glaucome en démonstration).

## Ce qui manque pour un produit de dépistage

| Manque | Ce qu'il faudrait | Effort |
|---|---|---|
| Comparaison sur le critère des produits | Fait le 24 décembre (repère) : valeurs dans la plage publiée sur une base sur quatre ; à confirmer sur une base jamais lue, par patient | Données à trouver |
| Décision par patient sur base indépendante | Une base jamais lue avec identifiant patient | Données à trouver |
| Spécificité au niveau des produits, sans perdre de sensibilité | Plus de données d'apprentissage | Plusieurs semaines |
| Cadre réglementaire | Qualifier la destination, déterminer les exigences applicables et réunir les preuves cliniques | Hors de la recette J90 |

## Décisions

Décidé le 29 décembre : K1 pour la version de recherche, pilote rétrospectif K1 en premier,
livrable de recherche seulement ([décisions](REPONSE_DEMANDES_23_DEC.md#huit-décisions-du-29-décembre)).
La diffusion de chaque fichier attend la vérification de ses droits. Le grade ≥ 2 reste un repère exploratoire par image.
