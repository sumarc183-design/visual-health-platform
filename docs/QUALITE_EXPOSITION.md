# Contrôle qualité : diagnostic d'exposition

Protocole exploratoire fixé le 9 novembre 2026, avant son premier calcul.
Objectif J30 : ajouter des mesures descriptives pour préparer l'étude des défauts
d'exposition, sans modifier le seuil de flou ou les décisions du pipeline.

## Protocole

- Source : images originales du découpage d'entraînement ODIR déjà utilisé par
  le projet, jusqu'à 120 images tirées sans remise, graine 0. Aucune image de
  validation ou de test n'est ouverte.
- Géométrie commune : `crop-mask`, 512 px, masque intérieur `retina_blur_mask`.
  Le fond noir et le bord du champ sont exclus des statistiques.
- Perturbations fixées : multiplier les canaux RGB par 0,25, 0,5, 1, 1,5 et 2,
  puis écrêter à 255. Le recadrage et le masque sont fixés avant la perturbation.
  C'est une simulation numérique, pas une modélisation physique de l'exposition.
- Mesures : luminance moyenne et médiane sur l'échelle 0–255, fraction des pixels
  de luminance ≤ 10 et ≥ 245. Ces niveaux définissent des statistiques de pixels ;
  ce ne sont pas des seuils de rejet d'images.
- Sortie : médiane et quartiles de chaque mesure par perturbation, commit et
  versions, empreinte SHA-256 de l'échantillon d'entrée. Aucun identifiant,
  annotation ou score individuel n'est publié.
- Aucun seuil n'est ajusté, aucune performance diagnostique n'est recalculée,
  aucune image n'est retirée de l'entraînement ni du parcours de prédiction.

Implémentation : `src/pipeline/exposure.py` et
`scripts/quality_exposure_diagnostics.py`.

```bash
"../.venv-audit/bin/python" scripts/quality_exposure_diagnostics.py \
    --odir-root data/raw/odir --out results/quality_exposure_diagnostics.json
```

## Critères de portée

La sensibilité de ces mesures à des perturbations synthétiques est un contrôle
technique. Elle ne prouve pas la détection de sous-exposition, surexposition,
cataracte ou autre défaut sur des images réelles. Aucune annotation réelle de
qualité n'est utilisée par ce diagnostic.

À faire : constituer des annotations explicites de défauts réels, définir une
calibration sur le train puis une évaluation distincte par patient, mesurer les
fausses alertes et la détection avant d'envisager une nouvelle règle de rejet.
La licence d'ODIR reste à clarifier, comme décrit dans
[DROITS_DONNEES.md](DROITS_DONNEES.md).

## Premier calcul (9 novembre 2026)

Exécuté sur 120 images du train, avec le code du commit `c7f8155`, sans
modification suivie au moment du calcul. Résultats complets :
[quality_exposure_diagnostics.json](../results/quality_exposure_diagnostics.json).

| Multiplicateur RGB | Luminance moyenne par image : médiane [Q1 ; Q3] |
|---|---|
| 0,25 | 23,5 [18,7 ; 29,8] |
| 0,5 | 47,0 [37,4 ; 59,5] |
| 1 (original) | 94,0 [74,8 ; 119,1] |
| 1,5 | 140,3 [110,4 ; 173,6] |
| 2 | 174,6 [143,1 ; 206,8] |

Les quartiles décrivent la dispersion entre les images, pas des intervalles de
confiance. La luminance suit le sens des perturbations, comme attendu par
construction. La fraction de pixels sombres reste nulle pour l'image médiane,
même après multiplication par 0,25 ; une image assombrie ne contient pas
nécessairement de pixels proches du noir. À ×2, la fraction médiane de pixels
très clairs est de 0,66 % [Q1 0,05 % ; Q3 8,33 %]. Ces seules fractions ne
constituent donc pas un détecteur général des défauts d'exposition.

Contrôles exécutés : 15 tests ciblés (exposition et contrôle qualité) réussis,
lint et format vérifiés ; sortie agrégée cohérente avec les cinq perturbations.
La suite complète précédente comptait 132 tests réussis avant l'ajout de cette
brique ; elle n'a pas été relancée depuis. Le diagnostic n'améliore pas encore
la détection mesurée de défauts réels : les annotations et l'évaluation distincte
restent à faire.

## Défauts réels : protocole exploratoire du 9 novembre

Plan fixé avant le calcul des scores réels, dans `scripts/quality_real_defects.py`.
Les annotations techniques viennent du `data.xlsx` original, y compris les yeux
retirés de `full_df.csv`. Les patients gardent leur split du projet. Les patients
du test et ceux absents du CSV nettoyé sont exclus ; leurs images ne sont pas ouvertes.

- Tous les yeux avec un des six mots-clés techniques source sont conservés ;
  120 yeux témoins sont tirés par split (graine 0). Un patient avec un défaut
  connu ne peut pas devenir témoin par l'autre œil.
- Critère principal : annotation source « low image quality ». Secondaire :
  « lens dust ». Ces mots-clés ne décrivent pas spécifiquement l'exposition ;
  leur absence ne certifie pas une image de bonne qualité.
- Nouvelle alarme exploratoire : luminance moyenne sous le percentile 2 des
  témoins du train. Comparateur : seuil de flou existant 4,16. Leur union est
  rapportée sans réglage supplémentaire. Le pipeline de prédiction reste inchangé.
- Évaluation sur les patients de validation : patient signalé si au moins un
  œil sélectionné est signalé. Sensibilité et fausses alertes ont des intervalles
  binomiaux exacts à 95 %. L'AUROC est calculée par image, avec bootstrap par
  patient (500 tirages) ; aucun IC d'AUROC si une classe compte moins de 10 patients.
- Les comptes source disponibles annoncent seulement 2 yeux « low image quality »
  en validation : aucune conclusion solide ne pourra être tirée sur ce critère.
  L'échantillon est enrichi en défauts ; il n'estime pas la prévalence réelle.
- Une revue visuelle de 24 images du train utilise des codes anonymes, sans
  affichage des mots-clés ni des scores. Les préannotations techniques sont
  provisoires, sans avis clinique, et restent sous `data/quality_review/`, hors Git.
  Elles ne servent ni à calibrer le seuil ni à évaluer la validation.

Préparation locale :

```bash
"../.venv-audit/bin/python" scripts/quality_real_defects.py \
    --odir-root data/raw/odir --prepare-only
```

Calcul après revue, sans sélection de variante selon le résultat : même commande
sans `--prepare-only`. Le JSON ne contient que des agrégats et les empreintes
de provenance ; images, mots-clés par œil, mesures individuelles et préannotations
restent locaux. Cette analyse reste exploratoire : les mots-clés et la validation
ODIR ont déjà été examinés dans des travaux antérieurs du projet.

## Résultats sur les défauts réels (9 novembre)

Code exécuté : `0e09729`, sans modification suivie. Analyse de 463 images :
303 du train (dont 120 témoins) et 160 de validation (dont 120 témoins,
110 patients). Les 646 patients du test ou absents du CSV nettoyé sont exclus.
Source : [quality_real_defects.json](../results/quality_real_defects.json).

Le seuil de luminance moyenne appris sur les 120 témoins du train vaut
**49,108 sur l'échelle 0–255**. Il n'est pas intégré au pipeline.
Les taux ci-dessous portent sur les patients, signalés si au moins un œil
sélectionné déclenche l'alarme ; intervalles exacts à 95 %.

| Alarme | « Low image quality » : 2 patients | « Lens dust » : 26 patients | Fausses alertes : 110 patients témoins |
|---|---|---|---|
| Luminance basse | 0/2 : 0 % [0 ; 84,2] | 1/26 : 3,8 % [0,1 ; 19,6] | 1/110 : 0,9 % [0,02 ; 5,0] |
| Flou existant | 0/2 : 0 % [0 ; 84,2] | 3/26 : 11,5 % [2,4 ; 30,2] | 0/110 : 0 % [0 ; 3,3] |
| Union des deux | 0/2 : 0 % [0 ; 84,2] | 3/26 : 11,5 % [2,4 ; 30,2] | 1/110 : 0,9 % [0,02 ; 5,0] |

**Aucune détection supplémentaire avec l'union aux seuils fixés**, mais une
fausse alerte de plus sur les témoins. Deux cas positifs ne permettent ni de
conclure à une sensibilité nulle dans la population, ni de valider un détecteur.
Les témoins n'étant pas certifiés sans défaut, ces fausses alertes sont définies
par rapport aux mots-clés source, pas à une adjudication experte.

Sur les 35 images « lens dust » de validation, l'AUROC par image vaut 0,530
[0,408 ; 0,665] pour la luminance basse et 0,756 [0,638 ; 0,856] pour le flou
(bootstrap par patient). Sur les 2 images « low image quality », les estimations
ponctuelles sont respectivement 0,504 et 0,900, sans IC selon le protocole :
l'effectif est trop faible pour une interprétation robuste. Aucune supériorité
statistique entre détecteurs n'est déduite de leurs intervalles séparés.

### Revue visuelle et suite

Les 24 images anonymisées du train ont reçu des préannotations techniques par
une revue visuelle automatisée : visibilité du fond d'œil, assombrissement,
zones très claires, voile/flou possible et artefacts. Deux vues externes de
l'œil ont été repérées. Les cas ambigus sont notés `uncertain`, et les mesures
d'exposition sont `not_applicable` lorsque le champ rétinien est absent.
Il ne s'agit pas d'annotations cliniques validées ni d'une seconde lecture humaine.

Les planches, la grille `review.csv`, la correspondance des codes et les mesures
individuelles sont sous `data/quality_review/`, hors Git. L'empreinte de la grille
et le compte des 24 préannotations provisoires sont enregistrés dans le JSON.
Ces préannotations n'ont pas été utilisées pour les performances ci-dessus.

Contrôles : 23 tests ciblés réussis ; lint et format vérifiés ; contrôle
indépendant du seuil train, de la disjonction des patients, des AUROC par les
rangs, des comptes d'alarmes par patient et de l'empreinte de la grille locale.
La suite complète n'a pas été relancée pour cette brique indépendante.

À faire : relecture humaine des préannotations et annotations spécifiques des
défauts sur un échantillon plus large, avec plusieurs lecteurs si possible.
Tout futur détecteur doit avoir son protocole fixé avant une nouvelle mesure.
Le résultat actuel ne justifie aucune nouvelle règle de rejet ; les défauts de
modalité (vue externe de l'œil) doivent aussi être traités séparément de l'exposition.

## Relecture humaine (9 novembre 2026)

Série équilibrée de 36 images du train ODIR, codes anonymes et ordre aléatoire :
18 images avec un mot-clé de qualité (hors poussière) et 18 témoins tirés au hasard
(`scripts/quality_real_defects.py --prepare-only`). Relectures et correspondances
restent locales (`data/quality_review_v2/`).

- **Deux lectures indépendantes** : Marc, seul et sans voir d'autre lecture, et une
  préannotation de l'assistant. Accord avant discussion, sur 36 images : fond d'œil
  visible 33, trop sombre 34, trop clair 29, flou 33, artefacts 33.
- **Définitions précisées après comparaison** : la plupart des désaccords venaient du
  sens des questions. « Trop sombre » ou « trop clair » veut dire *au point de cacher des
  détails*, pas seulement une photo sombre ou claire ; « fond d'œil visible » veut dire
  rétine visible (disque ou vaisseaux), même sans le cercle du champ. Ces désaccords ont
  été harmonisés après discussion ; les désaccords de jugement gardent la réponse de Marc.
- **Concordance avec les mots-clés d'ODIR** (lecture finale de Marc) : un défaut
  technique est vu sur 16 des 18 images à mot-clé, et sur 3 des 18 témoins.

Limites : un seul relecteur humain, non spécialiste, sur le train ; série trop petite
pour régler ou valider un seuil. Ces annotations ne servent à régler aucun seuil ; elles
servent seulement d'évaluation exploratoire (test B ci-dessous). Les grilles sont conservées
séparément : lecture initiale de Marc, préannotation de l'assistant, version harmonisée.

## Détecteur appris sur des défauts simulés (9 novembre 2026) : sans gain

Plan fixé avant le run (`scripts/quality_learned_detector.py`, commit `7855413`) :
600 images propres du train ODIR, chacune dupliquée avec un défaut simulé (flou,
sous-exposition, voile clair, taches, bande claire en bas), embeddings DINOv2-B figés,
régression logistique, seuil 0,5. Aucun vrai défaut à l'entraînement.

| Test (vrais défauts) | Détecteur appris | Détecteur actuel (luminance ou flou) |
|---|---|---|
| A. Validation ODIR, patients à mot-clé détectés | 3 / 31 | 3 / 31 |
| A. Fausses alertes sur les témoins | 6 / 110 | 1 / 110 |
| B. Relecture de Marc, patients avec défaut détectés | 3 / 18 | 4 / 18 |
| B. Fausses alertes, patients sans défaut confirmé | 0 / 8 | 0 / 8 |
| B. Signalés parmi les patients indéterminés (rapporté à part) | 0 / 9 | 0 / 9 |

AUROC du détecteur appris sur le test A : 0,56 [0,46 ; 0,67] ; aucun gain démontré.
Une explication possible, non démontrée par ce seul résultat : les défauts simulés ne
ressemblent pas assez aux vrais.

**Corrections après l'audit du 9 novembre**, sans changer le modèle (AUROC identique) :
au test B, une réponse « incertain » n'est plus comptée comme « aucun défaut » (trois
états, les indéterminés à part), et les taux se comptent par patient (36 images,
35 patients). Le premier rapport (3/19 et 4/19 images, 0/17 fausses alertes) reste archivé
dans `results/quality_learned_detector_initial.json` ; il porte `7855413-dirty` (seule une
conversion de types pour l'écriture JSON avait été corrigée). Les clés du cache des
images dégradées portent désormais le défaut, sa graine et la version du générateur.
Résultats : `results/quality_learned_detector.json` ; scores et modèle archivés localement.
Aucune règle de rejet ajoutée. Piste suivante : apprendre sur de vrais défauts annotés
(mots-clés ODIR, relecture humaine), ce qui demande plus d'annotations.

## Détecteur appris sur de vrais défauts (10 novembre 2026) : la poussière seulement

Plan fixé avant le run (`scripts/quality_real_detector.py`, commit `65325bc`) : mêmes
embeddings et mêmes tests que le détecteur simulé ; positifs = images d'entraînement
ODIR à mot-clé technique, hors patients de la relecture humaine ; négatifs = les 600
images propres déjà tirées ; régression logistique à classes équilibrées, seuil 0,5.

**Constat après coup** : les 18 images d'entraînement à défaut général (flou, sombre…)
appartiennent toutes à la série relue par Marc, réservée au test. Les 165 positifs
restants sont donc tous de la poussière : le modèle a appris la poussière, pas les
défauts généraux.

| Test (vrais défauts) | Appris sur vrais défauts | Détecteur actuel |
|---|---|---|
| A. Validation ODIR, patients à poussière seule détectés | 17 / 26 | 3 / 26 |
| A. Validation ODIR, patients à défaut général détectés | 0 / 5 | 0 / 5 |
| A. Fausses alertes sur les témoins | 25 / 110 | 1 / 110 |
| B. Relecture de Marc, patients avec défaut détectés | 2 / 18 | 4 / 18 |
| B. Fausses alertes, patients sans défaut confirmé | 2 / 8 | 0 / 8 |

AUROC au test A : 0,68 [0,58 ; 0,77], contre 0,56 pour le détecteur simulé : un signal
réel, mais porté par la poussière, avec beaucoup de fausses alertes au seuil fixé. Aucun
défaut général n'est appris faute d'exemples. Aucune règle de rejet ajoutée.

**Suite proposée** : pour apprendre les défauts généraux, il faut plus d'exemples annotés
que les 23 d'ODIR (train et validation). Options : relire davantage d'images (par exemple
les images écartées par le chargeur ODIR), ou une base annotée en qualité (comme
EyeQ, dérivée d'EyePACS, dont les conditions d'usage seraient à vérifier).

## Détecteur appris sur les notes d'experts de DeepDRiD (10 novembre 2026)

Plan fixé avant le run (`scripts/quality_deepdrid_detector.py`, commit `8ffb126`) :
DeepDRiD (CC BY-SA 4.0), cible = qualité globale jugée insuffisante pour le diagnostic par
ses experts ; apprentissage sur l'entraînement (1 200 images, 300 patients), mesure sur la
validation puis sur l'évaluation (400 images chacune, patients disjoints), lue une fois ;
mêmes embeddings DINOv2-B, régression logistique, seuil 0,5. Le JSON porte
`8ffb126-dirty` : seuls deux fichiers de documentation (droits, attributions) ont été
modifiés pendant le run, pas le code.

| DeepDRiD, évaluation (220 insuffisantes, 180 suffisantes) | Détecteur appris | Détecteur actuel |
|---|---|---|
| Sensibilité (images insuffisantes signalées) | 148 / 220 (0,67 [0,60 ; 0,75]) | 11 / 220 (0,05) |
| Spécificité (images suffisantes non signalées) | 103 / 180 (0,57 [0,48 ; 0,66]) | 175 / 180 (0,97) |
| AUROC (bootstrap par patient) | 0,69 [0,62 ; 0,75] | — |

Validation : AUROC 0,72 [0,67 ; 0,77], sensibilité 0,65, spécificité 0,69.

*Unité (correctif du 16 nov., audit du 15 nov.)* : sensibilité et spécificité sont des
taux par image ; chaque découpage compte 400 images pour 100 patients. Les IC entre
crochets sont groupés par patient (bootstrap, `scripts/quality_deepdrid_grouped_ci.py`,
[résultats](../results/quality_deepdrid_grouped_ci.json)) ; les IC binomiaux des résultats
d'origine, dont les champs `patients` comptent en fait des images, sont un peu trop
étroits. Les points ne changent pas.

**Les défauts graves sont bien repérés** (évaluation, détecteur appris) : netteté très
basse (note ≤ 4) 40 sur 44, cadrage sans disque ni macula (≤ 4) 11 sur 11, artefacts
couvrant plus d'un quart de l'image (≥ 6) 87 sur 107. La moitié des images de DeepDRiD est
notée insuffisante : beaucoup ont des défauts légers, d'où la spécificité modeste.

**Transfert vers ODIR, sans réentraînement** :

| Autre source | Détecteur appris sur DeepDRiD | Détecteur actuel |
|---|---|---|
| Validation ODIR, patients à mot-clé repérés | 21 / 31 | 3 / 31 |
| Validation ODIR, fausses alertes sur les témoins | 49 / 110 | 1 / 110 |
| Relecture de Marc, patients avec défaut repérés | 10 / 18 | 4 / 18 |
| Relecture de Marc, fausses alertes (sans défaut confirmé) | 1 / 8 | 0 / 8 |

AUROC au transfert ODIR : 0,61 (mots-clés ODIR, surtout de la poussière).

**Lecture** : c'est le premier détecteur qui repère la majorité des vrais défauts, sur deux
sources ; le détecteur actuel n'en voit presque aucun. Mais au seuil fixé, il signale
aussi beaucoup d'images correctes : il conviendrait à un **avertissement** (« qualité
douteuse, à vérifier »), pas à un rejet automatique. Le seuil d'un usage réel serait à
choisir sur la validation selon le compromis voulu, puis à confirmer. Aucune règle de
rejet ajoutée.

Réserves : DeepDRiD vient surtout d'un site (Nicheng) ; « insuffisant » suit la définition
de ses annotateurs ; ODIR et la relecture ont déjà servi ; licence CC BY-SA (portée pour un
modèle entraîné à faire vérifier, voir `DROITS_DONNEES.md`).

### Seuil d'avertissement (analyse secondaire, 10 novembre 2026)

Règle fixée après le run principal et avant ce calcul (`scripts/quality_deepdrid_threshold.py`,
commit `cedb922`) : plus petit seuil donnant au moins 0,90 de spécificité sur la
**validation** DeepDRiD, appliqué tel quel ailleurs. Seuil obtenu : 0,989 (les probabilités
de la régression sont très tranchées). Seconde lecture de l'évaluation, annoncée comme
telle ; le résultat principal reste celui du seuil 0,5.

| Seuil 0,989 | Défauts repérés | Images correctes signalées |
|---|---|---|
| DeepDRiD, validation (images) | 81 / 218 (0,37 [0,29 ; 0,46]) | 18 / 182 (0,10 [0,06 ; 0,14]) |
| DeepDRiD, évaluation (images) | 89 / 220 (0,40 [0,33 ; 0,48]) | 18 / 180 (0,10 [0,06 ; 0,15]) |
| ODIR, validation (patients) | 12 / 31 | 23 / 110 |
| Relecture de Marc (patients) | 7 / 18 | 1 / 8 |

À 10 % de fausses alertes, le détecteur repère 40 % des images insuffisantes de
l'évaluation, contre 5 % pour le détecteur actuel (à 3 % de fausses alertes). Le compromis
tient sur l'évaluation DeepDRiD, mais pas tout à fait sur ODIR (21 % de fausses alertes) :
un seuil se transfère mal d'une base à l'autre, comme pour les maladies. Pour un usage
réel, il faudrait le recalibrer sur le site concerné.

## Bases annotées en qualité : EyeQ écartée, BRSET candidate (12 novembre 2026)

**Mise à jour du 24 décembre 2026** : BRSET abandonnée le 23 décembre (accès PhysioNet non
obtenu). Ce qui suit est gardé tel qu'écrit le 12 novembre.

**Pour réunir plus de vrais défauts annotés, BRSET est la meilleure piste ; EyeQ ne
l'est pas.**

| Base | Annotations de qualité | Droits et accès | Verdict |
|---|---|---|---|
| [EyeQ](https://github.com/HzFu/EyeQ) | 28 792 images, trois niveaux (bonne 16 817, utilisable 6 435, à rejeter 5 540) | Images à télécharger depuis EyePACS (règlement limité à la compétition) ; étiquettes et code CC BY-NC-SA 4.0 | Écartée : mêmes limites qu'EyePACS |
| [BRSET](https://physionet.org/content/brazilian-ophthalmological/1.0.2/) | 16 266 images, quatre défauts notés par un ophtalmologiste spécialiste de la rétine : mise au point, éclairage, champ, artefacts (normal ou anormal) | PhysioNet Credentialed Health Data License 1.5.0 ; usage commercial accordé le 23 déc. 2026 ; compte accrédité, formation CITI, accord signé | **Candidate** : défauts séparés, comme ceux qu'on veut détecter |

D'après l'article de BRSET : mise au point insuffisante sur 542 images (3,3 %), champ
inadéquat sur 1 401 (8,6 %), éclairage sur 84 (0,5 %), artefacts sur 57 (0,3 %). Ces
chiffres viennent de l'article et d'une recherche, pas des fichiers ; ils seront vérifiés
au téléchargement.

Intérêt double : la même accréditation PhysioNet ouvre aussi BRSET comme seconde cohorte
de confirmation (voir `DROITS_DONNEES.md`). Démarches à faire par Marc : formation CITI
« Data or Specimens Only Research », puis demande d'accréditation sur PhysioNet (une
référence est demandée, par exemple le tuteur). Rien n'a été demandé ni téléchargé.

## Détecteur DeepDRiD : DINOv2-B, Green ou RETFound ? (20 novembre 2026, exploratoire)

Plan fixé avant calcul (`scripts/quality_backbone_comparison.py`, `b6376ca` ; contrôle de
reproduction corrigé avant lecture, `d2316b8` : le détecteur DINOv2-B recalculé sur Windows
s'écarte de 7×10⁻³ en probabilité de celui du Mac, coefficients à 3×10⁻³ près, même AUROC).
Même régression logistique sur les embeddings déjà calculés des 2 000 images, apprise sur
l'entraînement ; critère sur la validation : écart d'AUROC à DINOv2-B, borne basse > 0.
[Résultats](../results/quality_backbone_comparison.json).

| AUROC [écart à DINOv2-B, IC par patient] | DINOv2-B | Green | RETFound |
|---|---|---|---|
| Validation (critère) | 0,721 | 0,761 (+0,040 [−0,020 ; +0,096]) | 0,742 (+0,021 [−0,031 ; +0,077]) |
| Évaluation (seconde lecture) | 0,693 | 0,794 (+0,101 [+0,052 ; +0,156]) | 0,761 (+0,068 [+0,009 ; +0,125]) |
| Images insuffisantes repérées à 10 % de fausses alertes (validation) | 0,37 | 0,37 | 0,38 |
| Idem, évaluation, au seuil de la validation | 0,40 (10 %) | 0,44 (8 %) | 0,37 (6 %) |

**Critère non atteint** : sur la validation, ni Green ni RETFound ne fait mieux que DINOv2-B
de façon démontrée, et au même taux de fausses alertes les trois repèrent la même part
d'images insuffisantes. La proposition au tuteur reste donc celle du 10 novembre (DINOv2-B,
seuil 0,989). Signal à noter : les écarts vont dans le même sens sur les deux découpages et
sont nets en seconde lecture de l'évaluation, déjà lue le 10 novembre pour DINOv2-B ; ce
n'est pas une preuve. Le départager demanderait une base annotée en qualité jamais
utilisée (BRSET, ci-dessus). Pas de transfert mesuré : ODIR a déjà servi et fait partie du
pré-entraînement de Green.

## Détecteur DeepDRiD validé sur DDR, base indépendante (20 novembre 2026)

Plan fixé avant tout calcul d'embedding qualité sur DDR (`scripts/quality_ddr_validation.py`,
`6eb7245`). Détecteur du 10 novembre appliqué tel quel (coefficients archivés, scores de
validation DeepDRiD redonnés à 1,6×10⁻⁶ près), aucun réapprentissage. Embeddings DINOv2-B
calculés sur Kaggle (`scripts/quality_ddr_embeddings.py`, mêmes poids vérifiés par empreinte
des tenseurs `df4a90fee93f84ed`, même préparation). Cible : les 1 151 images que les lecteurs
de DDR n'ont pas pu grader (stade 5), parmi 13 673. IC par bootstrap sur 10 471 groupes
horaires approchant le patient. DDR n'a jamais servi à ce détecteur ni à DINOv2-B.
[Résultats](../results/quality_ddr_validation.json).

| DDR, toutes images | Valeur [IC 95 %] | Critère |
|---|---|---|
| AUROC « non gradable » | 0,803 [0,787 ; 0,820] | borne basse ≥ 0,70 : **atteint** |
| Fausses alertes au seuil 0,989 (images gradables) | 17 % [16 ; 18] | ≤ 20 % : **atteint** |
| Non gradables signalées au seuil 0,989 | 67 % [64 ; 69] | rapporté |
| Au seuil 0,5 : signalées / fausses alertes | 82 % / 39 % | rapporté |

Par découpage DDR, AUROC 0,81 (entraînement), 0,80 (validation), 0,79 (test), bornes basses
≥ 0,756 ; fausses alertes 21 %, 17 %, 12 %.

**Les deux critères sont atteints** : comme prévu au plan, la proposition du 25-11 peut être
présentée comme validée sur une base indépendante pour les défauts graves. Le seuil 0,989
se transfère : 17 % de fausses alertes sur DDR (10 % sur DeepDRiD, 21 % au transfert ODIR).
Ce n'est pas une validation des défauts légers : DDR ne marque que les images ingradables.

**Limite à présenter au tuteur** : les fausses alertes dépendent du stade de rétinopathie.
11,8 % au stade 0, 13 % au stade 1, 20 % au stade 2, 9 % au stade 3, mais **44 % au stade 4**
(rétinopathie proliférante, 913 images). Le détecteur confond une partie des fonds très
pathologiques (hémorragies, proliférations) avec une mauvaise image. Un avertissement
« qualité douteuse » ne doit donc jamais bloquer ni remplacer le dépistage : sur ces images,
c'est justement la maladie qui déclenche l'alerte. Valeurs par stade sans IC (rapportées,
hors critère).

### Seconde lecture : une vue plus complète que l'AUROC (20 novembre 2026, au soir)

Ajoutée **après** la lecture des critères, à la demande de Marc ; elle décrit, elle ne
valide rien et ne change pas la conclusion ci-dessus (`scripts/quality_ddr_second_reading.py`,
[résultats](../results/quality_ddr_second_reading.json)). IC par bootstrap sur les groupes
horaires.

| DDR, seuil | Sensibilité | Spécificité | VPP | VPN | F1 | Images signalées |
|---|---|---|---|---|---|---|
| 0,5 | 0,82 [0,80 ; 0,84] | 0,61 [0,60 ; 0,64] | 0,16 | 0,97 | 0,27 | 42 % |
| 0,9 | 0,75 [0,73 ; 0,78] | 0,73 [0,72 ; 0,75] | 0,21 | 0,97 | 0,32 | 31 % |
| **0,989** | **0,67 [0,64 ; 0,69]** | **0,83 [0,82 ; 0,84]** | **0,26 [0,25 ; 0,28]** | **0,96 [0,96 ; 0,97]** | **0,38** | **21 %** |
| 0,995 | 0,63 [0,60 ; 0,66] | 0,85 [0,84 ; 0,87] | 0,29 | 0,96 | 0,39 | 19 % |

- **Ce que vit l'utilisateur** : au seuil 0,989, une alerte sur quatre seulement est une
  vraie image ingradable (VPP 0,26), parce que ces images sont rares (8 % de DDR) ; en
  revanche une image non signalée est lisible dans 96 % des cas. Monter le seuil n'y change
  presque rien.
- **AUPRC** 0,37 [0,34 ; 0,40] (hasard : 0,08). **Brier** 0,32 [0,30 ; 0,33] : les scores ne
  sont pas des probabilités. Par déciles de score, la part d'images ingradables reste entre
  1 et 4 % sous 0,6 et ne monte qu'en haut (8 %, 16 %, puis 38 % au-dessus de 0,999). Le
  score ne s'affiche donc pas comme un risque ; seul le dépassement du seuil a un sens.
  Le décile le plus bas contient encore 3,8 % d'images ingradables : des défauts que le
  détecteur ne voit pas du tout (à identifier à la relecture, ci-dessous).
- **Fausses alertes par stade**, avec IC : 0 : 12 % [10 ; 13] ; 1 : 13 % [11 ; 16] ;
  2 : 20 % [19 ; 22] ; 3 : 9 % [6 ; 14] ; **4 : 44 % [40 ; 47]**. L'excès au stade 4 n'est pas
  un effet du hasard.
- **Seuil réglé par site** : un site qui viserait 10 % de fausses alertes sur ses propres
  images (entraînement DDR) obtient le seuil 0,999 ; appliqué au test DDR, il donne 5,5 % de
  fausses alertes mais ne signale plus que 45 % [40 ; 50] des images ingradables (VPP 0,43).
  Même au sein de DDR, le seuil 0,989 donne 21 % de fausses alertes sur l'entraînement et
  12 % sur le test : le taux varie d'un lot d'images à l'autre. Un seuil fixe, présenté comme
  un avertissement, est plus honnête qu'un réglage fin par site.
- **Robustesse des IC au regroupement** : groupes horaires à 2, 5 et 10 minutes (10 471,
  9 791 et 9 371 groupes) : IC de l'AUROC et des fausses alertes inchangés à 0,004 près. Le
  plus grand groupe (488 images, toutes au stade 0, prises en continu pendant 2 h 30) est un
  lot d'archive plutôt qu'un patient : le regroupement est prudent.

**L'alerte signale-t-elle un dépistage moins fiable ?** (DeepDRiD, exploratoire.)
Sur les 800 images de validation et d'évaluation de DeepDRiD (200 patients ; le détecteur
n'a appris que sur l'entraînement), 204 sont signalées à 0,989, dont 82 % jugées de qualité
insuffisante par les experts (45 % parmi les non signalées). Le dépistage alors servi
(V, `--dr-screening`) n'y est **pas moins bon** : AUROC 0,917 [0,876 ; 0,953] sur les images
signalées contre 0,898 [0,864 ; 0,929] sur les autres (écart −0,019 [−0,063 ; +0,023]),
sensibilité 0,94 dans les deux cas, spécificité 0,59 contre 0,47. Pas mesuré sur DDR (Green
l'a vu au pré-entraînement). Conséquence : l'avertissement dit que **l'image** est
douteuse, pas que **le résultat** l'est ; il ne doit pas suggérer d'ignorer le dépistage.

### Compléments du 23 novembre 2026 (calcul Kaggle, commit f35d75c)

Calcul `notebooks/kaggle_quality_ddr_extras.ipynb` (processeur, run sur f35d75c sans
modification), résultats dans `results/quality_ddr_second_reading.json`
(`ddr_vs_current_check`).

**Contrôle déjà servi par `predict.py` (flou, résolution) sur les 13 673 images DDR** :

| | Contrôle actuel | Détecteur proposé (0,989) |
|---|---|---|
| AUROC (non gradables) | 0,689 [0,663 ; 0,715] | 0,803 [0,787 ; 0,820] |
| Non gradables signalées | 0,13 [0,11 ; 0,15] | 0,67 [0,64 ; 0,69] |
| Fausses alertes | 0,003 [0,002 ; 0,004] | 0,17 [0,16 ; 0,18] |
| VPP | 0,82 [0,76 ; 0,87] | 0,26 [0,25 ; 0,28] |

Écart d'AUROC +0,115 [+0,090 ; +0,140] en faveur du détecteur. Les deux ne font pas le même
travail : le contrôle actuel refuse peu d'images (184) mais presque toujours à raison ; le
détecteur en repère cinq fois plus, avec beaucoup de fausses alertes. Ils sont
complémentaires : garder le contrôle actuel tel quel, le détecteur seulement en
avertissement.

**Relecture des 105 images** (`results/quality_ddr_review_sample.csv`, planches locales
`reports/ddr_quality_review/`, non versionnées). Le score recalculé en local redonne celui du
cache (cosinus ≥ 0,9999999, écart de score ≤ 10⁻⁵). Lecture non clinique de 24 planches
(6 tirées au sort par catégorie, graine 0), à faire confirmer par un ophtalmologiste :

- **Alertes justes** : défauts nets (surexposition, image sombre, voile, ombre de paupière).
- **Fausses alertes au stade 4** : plusieurs images ont aussi un défaut visible (voile,
  ombre, éclairage inégal, reflet), en plus des lésions sévères (cicatrices de laser,
  hémorragies, prolifération). Une partie de ces « fausses » alertes relève donc plutôt
  d'une note DDR discutable ou d'une pathologie qui ressemble à un défaut ; ce n'est pas
  mesurable sans nouvelle annotation.
- **Fausses alertes au stade 0** : la plupart des images semblent correctes, avec parfois un
  éclairage inégal ; ce sont de vraies erreurs, souvent avec un score saturé à 1,000 (scores
  non calibrés, déjà noté).
- **Non gradables manquées** : surtout des images uniformément voilées ou jaunâtres, peu
  contrastées, à score bas ; une image n'est **pas un fond d'œil** (peau ou paupière, score
  0,973, juste sous le seuil, `test/007-8888-605`). Le routeur de modalité de `predict.py`,
  passé sur l'image 224 px des 105 planches (l'original n'est pas sur ce poste), la classe
  « inconnue » (fond d'œil 0,74, dermoscopie 0,22 ; seuil 0,9) : `predict.py` afficherait
  son avertissement de type d'image. Une seule autre planche est classée « inconnue », une
  vraie alerte (`train/007-7733-601`, fond d'œil 0,45) ; les 103 autres sont reconnues
  comme fonds d'œil. Contrôle indicatif, sur une image déjà recadrée et réduite.
- **Cartes d'occlusion** : environ la moitié de l'effet positif tombe hors du disque
  rétinien (médiane 0,47 à 0,59 selon la catégorie, sans différence nette entre elles).
  Le détecteur s'appuie sur les bords et le fond noir autant que sur la rétine. Les cartes
  n'expliquent donc pas les erreurs et ne doivent pas être montrées comme justification de
  l'avertissement.

### Intégration à `predict.py` (accordée au Point du 25-11)

**Préparée le 23 novembre, accordée par le tuteur le 25 novembre** en simple avertissement,
avec le message révisé après la relecture par un ophtalmologiste :
`predict.py --quality-warning` (désactivé par défaut, fonds d'œil seulement), `src/pipeline/quality_warning.py`. De l'image d'origine au score, la chaîne
redonne les scores archivés des 400 images de validation DeepDRiD (écart ≤ 1,3×10⁻⁵, aucune
décision changée au seuil ; `scripts/check_quality_warning.py`,
`results/quality_warning_check.json`).

Si le tuteur accepte, une option `--quality-warning` calculerait le score DINOv2-B en plus de
la prédiction, sans jamais bloquer ni modifier le résultat. Message proposé (révisé le
25 novembre après la relecture ci-dessous) :

> Visibilité réduite sur cette photo, à vérifier (détecteur appris sur DeepDRiD). La gêne
> peut venir de la prise de vue ou de l'œil lui-même (lésion, opacité), surtout en cas de
> rétinopathie sévère. Environ une image signalée sur quatre est jugée non gradable :
> vérifiez l'image ou reprenez la photo si possible. Le résultat ci-dessous reste affiché ;
> il n'est pas démontré moins fiable sur ces images.

Version du 23 novembre, remplacée : « Qualité d'image douteuse […] Les rétinopathies sévères
déclenchent souvent cet avertissement à tort. » La relecture montre que la plupart de ces
alertes correspondent à une vraie gêne de lecture.

**Relecture par un ophtalmologiste (25 novembre 2026, descriptive, hors critères du plan).**
60 planches de l'échantillon tiré le 20 novembre (graine 42), un seul lecteur, sans aveugle
(le nom des fichiers donnait la catégorie et le score). Question : la photo est-elle assez
lisible pour une gradation complète de la rétinopathie (seuil strict, critères de qualité du
dépistage NHS) ?

| Groupe relu | Lisibles | IC 95 % (Wilson) |
|---|---|---|
| Stade 4 signalé par le détecteur | 9 / 30 | 30 % [17 ; 48] |
| Non gradable pour DDR, non signalé | 0 / 30 | 0 % [0 ; 11] |

- Stade 4 : 21 images sur 30 ont une visibilité réellement réduite, mais pas toujours par un
  défaut de prise de vue : une lésion ou une opacité peut masquer la rétine, et la cause d'un
  voile reste parfois indéterminable sur une seule photo. Les 44 % de fausses alertes au
  stade 4 surestiment donc l'erreur du détecteur ; l'ordre de grandeur des vraies fausses
  alertes n'est pas estimé ici (échantillon petit, non prévu par le plan).
- Images manquées : les 30 avis concordent avec DDR. Un cas typique : papille nette, région
  maculaire masquée ; le détecteur passe à côté d'un défaut localisé.
- Les avis par image restent en local (fichier dérivé de DDR) ; seuls ces totaux sont publiés.

Pour la fiche du modèle : « Avertissement qualité : DINOv2-B figé + régression logistique
(DeepDRiD, notes d'experts), seuil 0,989. Validé sur DDR (base indépendante) pour les images
non gradables : AUROC 0,80 [0,79 ; 0,82], sensibilité 0,67, 17 % de fausses alertes (44 % sur
les rétinopathies proliférantes). Non validé pour les défauts légers. Coût : un passage
DINOv2-B en plus par image. »
