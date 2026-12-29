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

## Résultat (29 décembre 2026, passage unique)

Calcul lancé une seule fois après le commit du plan (`6579653`) ; résultat dans
`results/k1_calibration.json`. Recalage global appris sur la validation EyePACS de K1 (998 images,
263 positives) : a = 0,707, b = −0,185.

| Base (unité) | Images, positives | ECE brute [IC 95 %] | Pente | ECE, recalage global | ECE, recalage local (« test ») |
|---|---|---|---|---|---|
| MMRDR (image) | 11 118, 4 539 | **0,028** [0,023 ; 0,033] | 0,85 | 0,031 | **0,011**, écart −0,016 [−0,020 ; −0,004] |
| SUSTech-SYSU (image) | 1 151, 520 | **0,039** [0,032 ; 0,051] | 1,52 | 0,065 | **0,014**, écart −0,031 [−0,036 ; −0,014] |
| Paraguay (image) | 1 437, 726 | **0,022** [0,016 ; 0,038] | 0,89 | 0,033 | 0,026, écart −0,003 [−0,010 ; +0,008] |
| DeepDRiD (patient) | 2 000, 1 086 | 0,067 [0,054 ; 0,088] | 0,56 | **0,038** | 0,048, écart −0,026 [−0,043 ; +0,002] |
| Messidor-2 (patient) | 1 744, 727 | 0,077 [0,062 ; 0,097] | 0,62 | **0,049** | **0,048**, écart −0,045 [−0,048 ; −0,012] |
| Jichi, « test » (patient) | 2 697, 847 | 0,071 [0,060 ; 0,087] | 0,66 | 0,061 | sans objet (scores sur cette moitié seulement) |

En gras : ECE ≤ 0,05. Pente : régression logistique du stade ≥ 1 sur le logit du score ; sous 1,
les scores sont trop tranchés.

**Critères**

1. **Non atteint.** Le score brut est calibré sur trois bases (MMRDR, SUSTech-SYSU, Paraguay),
   pas sur DeepDRiD, Messidor-2 ni Jichi, où il est trop tranché (pente 0,56 à 0,66).
2. **Non atteint.** Le recalage global améliore DeepDRiD, Messidor-2 et Jichi, mais dégrade
   SUSTech-SYSU (0,039 → 0,065) et le Paraguay (0,022 → 0,033), et laisse Jichi à 0,061.
3. **Atteint sur MMRDR, SUSTech-SYSU et Messidor-2.** Non atteint au Paraguay, déjà calibré
   sans recalage, ni sur DeepDRiD, où la borne haute de l'écart (+0,002) touche zéro.

**Lecture**

- En moyenne, le score de K1 suit la fréquence observée (par exemple 0,54 contre 0,54 sur
  DeepDRiD). Son seuil très bas (0,0452) vient de la sensibilité visée de 0,90, pas d'un score
  écrasé vers 0.
- Aucun recalage unique ne convient partout : les bases tirent en sens opposés.
- Un recalage appris sur une partie d'un site rend le score lisible sur le reste de ce site dans
  trois cas sur cinq ; ailleurs, le score brut l'était déjà ou le gain n'est pas établi.

**Conséquence (prévue par le plan)** : le score de K1 reste affiché comme un score, jamais comme une
probabilité ; aucun recalage global n'est servi ; le recalage par site (`scripts/recaler_site.py`)
est documenté comme le moyen de rendre le score lisible sur un site, après validation sur d'autres
patients de ce site. Aucun seuil servi ne change. Bases déjà lues : pas une validation indépendante.
