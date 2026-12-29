# Plan : calibration propre à K1, réseau classique du dépistage

**Statut : écrit le 29 décembre 2026, avant tout calcul.** Aucune mesure de calibration de K1
n'a été faite. Les mesures publiées jusqu'ici (ECE 0,11 à 0,12 hors du site d'apprentissage,
recalage de Jichi) portent sur V. Le commit qui ajoute ce fichier et `scripts/k1_calibration.py`
sert d'empreinte. Le calcul n'est lancé qu'après ce commit, une seule fois.

## Pourquoi

Le tuteur a demandé un score de confiance. Si K1 remplace V pour le dépistage, on ne sait pas
si son score peut se lire comme une probabilité. Le seuil servi très bas (0,0452) laisse
penser que non. Trois questions :

1. Le score brut de K1 est-il calibré sur des bases qu'il n'a pas apprises ?
2. Un recalage unique, appris sur sa propre validation EyePACS, suffit-il partout ?
3. Un recalage appris sur une partie d'un site rend-il le score lisible sur le reste du site ?

## Données

Scores de K1 déjà calculés (empreinte 3ba3997dfb046538 vérifiée, mêmes clés). Toute
rétinopathie : stade ≥ 1. Aucune nouvelle inférence.

| Base | Unité de tirage | Images | Remarque |
|---|---|---|---|
| Validation EyePACS de K1 | patient | 998 | sert seulement à apprendre le recalage global (question 2) |
| MMRDR | image | toutes | pas d'identifiant patient |
| SUSTech-SYSU | image | toutes sauf le stade 5 (traités) | comme le plan « à adresser » |
| Paraguay | image | doublons exacts retirés | même découpage 718 / 719 que le seuil local |
| DeepDRiD | patient | 2 000 | |
| Messidor-2 | patient | 1 744 | |
| Jichi, moitié « test » | patient | 2 697 | scores de K1 disponibles sur cette moitié seulement : pas de question 3 |

Toutes ces bases ont déjà servi au projet : ce n'est pas une validation indépendante.

## Mesures et critères

ECE à 15 classes d'égal effectif (`expected_calibration_error`, comme le plan de Jichi). IC à
95 % par bootstrap sur l'unité de tirage (1 000 tirages, graine 42), apparié pour les écarts.
Recalage : Platt à deux paramètres sur le logit du score (`scripts/recalibration_site.py`).
Le seuil de 0,05 porte sur l'ECE elle-même, comme pour Jichi : sur 500 à 1 000 images, même un
score parfaitement calibré peut avoir une borne haute au-dessus de 0,05. L'IC est rapporté.

| | Mesure | Critère |
|---|---|---|
| **1, principal** | score brut de K1, chaque base sauf EyePACS | ECE ≤ 0,05 sur **chaque** base |
| **2** | Platt appris sur la validation EyePACS, appliqué tel quel | ECE ≤ 0,05 **et** borne haute de l'écart après − avant < 0, sur chaque base |
| **3** | Platt appris sur la moitié « réglage » du site, mesuré sur « test » | même double critère, base par base |

Question 3 : moitiés stratifiées par stade (maximal pour un patient), graine 42, par patient
quand la base a des identifiants, par image sinon. Pour le Paraguay, découpage de
`k1_paraguay_seuil_local.halves`. Une base dont la moitié « test » compte moins de 100 positifs
ou moins de 100 négatifs est rapportée sans verdict.

Rapportés sans critère : Brier, pente et ordonnée de calibration (régression logistique du
stade ≥ 1 sur le logit du score), probabilité moyenne contre fréquence observée, courbe de
fiabilité.

## Conséquence prévue

- **1 non atteint** : le score de K1 reste affiché comme un score, jamais comme une
  probabilité, comme aujourd'hui pour V.
- **2 atteint** : un recalage global peut être servi avec K1. Non atteint : aucun recalage
  global n'est servi.
- **3 atteint sur une base** : le recalage par site (`scripts/recaler_site.py`) est documenté
  comme le moyen de rendre le score lisible sur ce site, après validation sur d'autres patients.
  Non atteint : il ne l'est pas, et la note du site le dit.

Les résultats sont publiés tels quels, favorables ou non. Aucun seuil servi ne change.

## Réserves

- Calibration par image, sauf l'unité de tirage. La règle par patient n'est pas recalée ici.
- La calibration dépend de la fréquence de la maladie dans chaque base : un recalage global ne
  peut pas convenir à des bases de fréquences très différentes. C'est ce que la question 2 vérifie.
- EyePACS : licence de la compétition, scores gardés en local ; totaux seulement.

## Exécution

`python scripts/k1_calibration.py` sur le PC, CPU, quelques secondes ; passage unique
(`single_run`) ; écrit `results/k1_calibration.json`.
