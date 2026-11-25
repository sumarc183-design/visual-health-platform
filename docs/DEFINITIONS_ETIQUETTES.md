# Définitions des étiquettes selon les bases

Les bases n'appellent pas la même chose « rétinopathie », « non gradable » ou « mélanome ».
Une partie des écarts de résultats entre bases vient de là, et pas seulement du modèle. Ce
tableau rassemble, pour chaque base utilisée, ce que dit l'étiquette d'origine et ce que le
projet en fait.

Sources : les chargeurs de `src/data/`, les scripts de confirmation et
[DROITS_DONNEES](DROITS_DONNEES.md). Les cases « à vérifier » ne sont pas documentées dans
le dépôt et doivent être relues dans la publication de la base avant d'être citées.

## Fond d'œil : rétinopathie diabétique

| Base | Étiquette d'origine | Qui a gradé | Unité | Non gradable | Usage dans le projet |
|---|---|---|---|---|---|
| Messidor-2 | Stades 0 à 4, adjudiqués (Krause et al. 2018, miroir Kaggle `google-brain/messidor2-dr-grades`) | Adjudication entre spécialistes (détail : à vérifier) | Image d'un œil, examens de 2 yeux | Colonne `adjudicated_gradable` ; 4 images écartées | Confirmation de Green ; toute rétinopathie = stade ≥ 1 |
| DDR | Stades 0 à 4, et 5 = non gradable (Li et al. 2019) | À vérifier | Image ; aucun identifiant patient | Stade 5 (1 151 images sur 13 673) | Confirmation et dépistage (images gradables) ; cible de la validation qualité (stade 5) |
| DeepDRiD | Stade de rétinopathie, et notes de qualité séparées (`Overall quality`, artefacts, netteté, champ) | Experts (Liu et al. 2022 ; détail : à vérifier) | Œil, 2 images par œil, 500 patients | Note `Overall quality` = 0 (1 062 images sur 2 000) ; les images restent gradées | Confirmation de Green et dépistage ; apprentissage du détecteur qualité |
| IDRiD | Stades de rétinopathie et lésions dessinées au pixel (segmentation : 81 images) | Experts (Porwal et al. ; détail : à vérifier) | Image | Non défini dans la partie utilisée | Confirmation (gradation) ; mesure de la localisation (lésions) |
| EyePACS | Stades 0 à 4 (compétition Kaggle 2015) | Cliniciens d'un programme de dépistage américain (nombre de lecteurs : à vérifier) | Image d'un œil, 2 yeux par patient | Pas de classe dédiée ; images de qualité variable gardées | Apprentissage et seuil du dépistage (`--dr-screening`) |
| APTOS 2019 | Stades 0 à 4 | Cliniciens d'Aravind Eye Hospital (Inde) | Image ; aucun identifiant patient | Pas de classe dédiée | Analyses externes ; écartée de l'apprentissage (format d'image lié au diagnostic) |
| RFMiD | 45 pathologies binaires, dont `DR` (toute rétinopathie, sans stade) | À vérifier | Image | Pas de classe dédiée | Apprentissage de la tête multi-pathologies (28 classes) et du dépistage |
| ODIR-5K | 8 catégories par **patient** (N, D, G, C, A, H, M, O), et mots-clés par œil | À vérifier | Patient (colonnes) ou œil (mots-clés) | Mots-clés de qualité (ex. « low image quality ») | Étiquettes reconstruites **par œil** depuis les mots-clés : copier la colonne patient sur l'image étiquetait faux 20,8 % des images |

**Ce qui change d'une base à l'autre**

- **Seuil de la maladie** : le projet appelle « rétinopathie » tout stade ≥ 1, et « à
  adresser » le stade ≥ 2. RFMiD et ODIR n'ont pas de stade : leur « DR » ou « D » inclut les
  formes légères, sans qu'on puisse les séparer.
- **Non gradable** : seul DDR a une classe « non gradable » au même niveau que les stades.
  DeepDRiD note la qualité à part et grade quand même. Les autres bases n'en disent rien.
  Un détecteur qualité ne se mesure donc vraiment que sur DDR (cible) et DeepDRiD (notes).
- **Unité** : l'étiquette porte sur l'image, l'œil ou le patient selon la base. C'est la
  cause de l'erreur d'ODIR, et ce qui conditionne le dépistage par patient
  ([plan](plans/depistage_par_patient.md)) : seules DeepDRiD, Messidor-2 et EyePACS
  permettent de regrouper les yeux d'un même patient.
- **Qualité de la vérité** : une adjudication entre plusieurs spécialistes (Messidor-2) est
  plus fiable qu'une lecture unique. Une même performance n'a donc pas le même sens sur
  toutes les bases.

## Peau : diagnostics des lésions

| Base | Diagnostics | Confirmation | Images | Usage dans le projet |
|---|---|---|---|---|
| ISIC 2019 | 8 diagnostics (dont mélanome, nævus, carcinome basocellulaire) | En partie par histologie (proportion : à vérifier) | Dermoscopie | Apprentissage de la tête peau servie |
| ISIC 2020 | Mélanome contre bénin ; beaucoup de lésions sans diagnostic précis | Mélanomes confirmés par histologie ; bénins en partie par suivi ou consensus (à vérifier) | Dermoscopie | Essais de transfert (têtes non servies) ; sans les lésions « unknown », il reste 6 000 images à diagnostic connu |
| DERM12345 | 8 diagnostics utilisés | 1 167 lésions confirmées par histologie (tous les cancers et une partie des autres) | Dermoscopie, 1 627 patients | Validation externe de la tête servie (AUROC 0,947) |
| MILK10k | Diagnostics de lésions | 96 % confirmées par histologie | Dermoscopie et photo clinique | Confirmation de PanDerm |
| PAD-UFES-20 | Diagnostics de lésions ; carcinomes et mélanomes confirmés par biopsie | 1 342 images biopsiées ; les autres sur avis clinique | Photo de smartphone | Test de l'ancienne tête DINOv2-B et du routeur ; PanDerm n'y est pas mesurée |

**Ce qui change d'une base à l'autre**

- **Mélanome** : il est confirmé par histologie dans toutes les bases, mais les lésions
  bénignes le sont plus ou moins (histologie, suivi, simple avis). Plus la part d'avis
  simples est grande, plus les « bénins » peuvent contenir des erreurs.
- **Type d'image** : la tête servie est apprise et validée en dermoscopie. Les photos de
  smartphone (PAD-UFES-20) sont un autre problème, d'où l'avertissement « aide en
  dermoscopie seulement ».
- **Sur PAD-UFES-20**, restreindre aux 1 342 images biopsiées change la mesure : l'AUROC
  macro de l'ancienne tête DINOv2-B passe de 0,667 à 0,624, et celle de la tête apprise
  dans la base de 0,881 à 0,804 ([DERMATOLOGIE](DERMATOLOGIE.md)). La façon dont la vérité
  terrain est établie pèse donc dans le résultat.

## À compléter

- Relire les publications pour remplacer les « à vérifier » : nombre et statut des
  lecteurs, règles d'adjudication, part de confirmation histologique.
- Ajouter une ligne pour toute nouvelle base, avant de l'utiliser.
