# Adapter Visual Health à un nouveau site

**Décision du 30 décembre.** Le seuil recommandé reste le seuil fixé d'avance de K1 (0,0452),
qui manque le moins de cas au prix de fausses alertes. Un seuil recalé sur le site n'est pas
recommandé : il réduit les fausses alertes en manquant plus de cas.

**Mise à jour du 29 décembre.** Le [pilote K1](PILOTE_K1.md) sépare estimation,
validation et test final. Les mesures historiques ci-dessous portent sur les modèles
précédents, en particulier V pour la calibration. Les effectifs dépendent de la population.

*État au 17 décembre 2026. Projet de recherche, pas un dispositif médical. Les temps de calcul
ont été mesurés le 30 novembre sur le PC du projet (Intel Core i9-13900H, 32 Go, sans carte
graphique). Les effectifs conseillés sont un calcul, complété les 7, 8 et 17 décembre par des
mesures sur quatre bases publiques (FDR26, PAPILA, HYGD et Jichi, ci-dessous).*

## Pourquoi adapter

Les modèles de fondation restent figés : un site n'a pas à réentraîner de gros modèle. Ce qui
se transpose mal d'un site à l'autre, c'est **le seuil de décision** et, dans une moindre
mesure, la tête linéaire. Trois constats du projet le montrent :

| Constat | Base | Ce qui change |
|---|---|---|
| Glaucome : seuil fixé sur AIROGS | PAPILA (autre cohorte : appareil, population et définition du glaucome différents) | sensibilité 0,86 sur ODIR, mais **0,29** sur PAPILA ; l'ordonnancement (AUROC 0,83) tient |
| Rétinopathie : score hors du site d'apprentissage | DeepDRiD, Messidor-2 | score de V mal calibré (ECE 0,11 à 0,12) : il ne se lit pas comme une probabilité ; celui de K1 l'est mieux, sans atteindre 0,05 sur ces deux bases |
| Mélanome : population de dépistage | ISIC 2020 | sensibilité 0,49 au seuil choisi sur ISIC 2019, contre 0,92 sur DERM12345 |

Conclusion : sur un nouveau site, on **vérifie** le seuil sur ses propres images avant tout
usage, et on le **recale** si la sensibilité visée n'est pas tenue.

**Mesuré sur FDR26 (Maroc, 7 décembre 2026,** [plan et résultat](plans/adaptation_fdr26.md)**).**
Au seuil servi de V, le dépistage ne repérait que 62 % des rétinopathies. Seuil recalé sur la moitié
des patients (même règle : sensibilité visée 0,90), testé sur l'autre moitié : sensibilité
**0,874 [0,853 ; 0,895]** (critère ≥ 0,80 atteint), spécificité 0,37, sensibilité « à
adresser » 0,93. Avec **100 patients annotés**, 99 % des tirages tiennent une sensibilité d'au
moins 0,80 (95,5 % avec 50 patients, 100 % à partir de 200). Seule la valeur du seuil change :
ni le modèle ni la tête.

**Mesuré sur Jichi (Japon, 17 décembre 2026,** [plan et résultat](plans/jichi.md)**).** Le recalage des
probabilités fonctionne (ECE 0,103 → 0,032) ; compter **200 patients annotés** pour un résultat stable.
Le seuil local rend la sensibilité visée (0,904 par patient), mais il ne réduit pas les fausses
alertes : 38,5 pour 100 examens contre 28,6 au seuil servi de V.

**Mesuré aussi pour le glaucome (8 décembre 2026)**, seuil choisi sur une moitié des patients
et appliqué à l'autre, dans les deux sens :

| Site | Sensibilité au seuil gelé | Sensibilité au seuil adapté | Spécificité au seuil adapté | 100 patients : tirages ≥ 0,80 |
|---|---|---|---|---|
| [PAPILA](plans/adaptation_papila.md) (Espagne), 87 glaucomes | 0,287 | 0,874 [0,802 ; 0,941] | 0,44 | 89 % |
| [HYGD](plans/glaucome_hygd.md) (Israël), 548 images de glaucome | 0,739 | 0,898 [0,868 ; 0,928] | 0,36 | 99,8 % |

Critère (borne basse ≥ 0,80) atteint sur les deux sites, de justesse sur PAPILA. **Limite** :
recaler le seuil rend la sensibilité, pas la qualité du classement. Sur HYGD, l'AUROC n'est que
de 0,764 : la spécificité reste basse, et seule une meilleure tête pourrait la relever. Une tête apprise
sur quatre bases a été essayée : aucun gain sur un site neuf, Chákṣu (AUROC 0,650 pour les deux
têtes, [plan et résultat](plans/glaucome_v2.md)).

## Ce que le site doit fournir

- Des images **désidentifiées**, prises avec l'appareil et le protocole du site, avec leur
  étiquette (diagnostic posé par le site), l'œil ou la localisation, l'appareil, une classe
  d'âge et le sexe.
- Un code patient anonyme, pour que les deux yeux d'une même personne restent du même côté
  du découpage et que les intervalles de confiance soient calculés par patient.
- **Ordre de grandeur pour vérifier ou recaler un seuil** : la sensibilité est mesurée sur
  les cas positifs. Pour une sensibilité de 0,90, l'IC à 95 % (Wilson) vaut :

  | Cas positifs | IC à 95 % autour de 0,90 |
  |---|---|
  | 50 | [0,79 ; 0,96] |
  | 100 | [0,83 ; 0,95] |
  | 150 | [0,84 ; 0,94] |
  | 300 | [0,86 ; 0,93] |

  Il faut donc **au moins une centaine de cas positifs**, et plutôt 150, plus quelques
  centaines de cas négatifs pour la spécificité. Pour une maladie rare, l'IC reste large :
  l'étude est alors présentée comme un pilote.
- Pour réapprendre une tête (si le recalage du seuil ne suffit pas) : quelques milliers
  d'images annotées, découpées par patient en apprentissage, validation et test.

## Les étapes et leur coût

| Étape | Ce qui se passe | Temps mesuré |
|---|---|---|
| 1. Plan d'analyse | question, critère et découpage fixés avant de voir une image | une semaine après la description des données |
| 2. Contrôle des doublons | images presque identiques regroupées avant le découpage | quelques minutes |
| 3. Représentations | chaque image passe une fois dans le modèle figé | environ 0,5 s par image après environ 10 s de démarrage (rétine 0,5 s, peau 0,6 s) |
| 4. Vérification du seuil | sensibilité et spécificité au seuil servi, avec IC par patient | quelques secondes |
| 5. Recalage du seuil (option à la demande du site, non recommandée : moins de fausses alertes, plus de cas manqués) | Seuil candidat dès 100 images. Activation conditionnée aux effectifs, à la sensibilité et aux fausses alertes sur un lot séparé. [Mode opératoire](guide/prediction.md#probabilité-et-seuil-recalés-sur-un-site) | selon les effectifs |
| 5 bis. Recalage des probabilités (option) | Platt (deux paramètres) appris sur une partie des patients du site, pour que le score se lise comme une probabilité ; seul, il ne change pas les décisions (`--sans-seuil`). Mesuré : ECE ramenée sous 0,05 sur DeepDRiD (0,119 → 0,028) et IDRiD (0,148 → 0,046), pas sur Messidor-2 (0,127 → 0,075), et sur Jichi (0,103 → 0,032), pour V. Pour K1 (29 déc.), recalage sur le site sous 0,05 sur les cinq bases testées ([calibration de K1](plans/k1_calibration.md)) ; à confirmer sur le site. Outil : `scripts/recaler_site.py`, puis `predict.py --site-calibration` ; au moins 50 patients, 200 conseillés | quelques secondes |
| 6. Nouvelle tête (si besoin) | tête linéaire réapprise sur les représentations | 0,8 s pour 1 000 images, 10 s pour 12 000 |
| 7. Rapport | tous les résultats et leurs limites, résultats négatifs compris | deux semaines après l'analyse |

Exemple : 2 000 images d'un site demandent environ 17 minutes de calcul pour les
représentations, puis quelques secondes pour le reste. Le coût réel est dans la collecte et
l'annotation des images, pas dans le calcul.

**Remesuré le 24 décembre 2026** (PC sans GPU, PyTorch sur 14 fils, `predict.py` sur 9 images après une
première de réchauffe) : modèle 0,45 s par image en rétine et 0,56 s en peau, plus 0,2 à 0,3 s
pour le contrôle du type d'image. Au démarrage : 5,5 s d'imports, puis 0,4 s (rétine) ou 4,9 s
(peau) de chargement du modèle et 1,3 s pour le routeur. Le temps reste inférieur à une seconde
par image. Aucune accélération n'a été entreprise.

## Où tourne le calcul

Sur un seul ordinateur à accès contrôlé, sans carte graphique ni service en ligne. Les images
ne sont ni envoyées dans le cloud, ni redistribuées. Si le site ne peut pas faire sortir ses
données, le calcul peut être fait chez lui, sur un ordinateur portable ordinaire.

## Ce que le site obtient

- Le seuil recommandé vérifié sur ses appareils, avec la sensibilité et la spécificité
  mesurées sur ses propres images et leurs IC ; un seuil recalé seulement en comparaison, à sa
  demande.
- La liste des limites constatées : sous-groupes moins bien classés, images inexploitables,
  cas où le seuil ne tient pas.
- Un rapport écrit, partagé avant toute présentation.

## Ce qui reste incertain

- La procédure est mesurée sur quatre bases publiques (FDR26, PAPILA, HYGD, Jichi : un seul centre
  chacune, prévalence enrichie), et pour K1 au Paraguay (exploratoire, par image), pas encore chez un
  site partenaire.
- Un seuil recalé sur un site ne vaut que pour ses appareils et sa population.
