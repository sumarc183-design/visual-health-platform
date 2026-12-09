# Plan : la seconde carte de `--explain` sur des images sans rétinopathie

**Statut : analyse courte sur données publiques, lancée sans validation préalable du tuteur
selon la règle du 9 décembre 2026 (plan et script commités avant tout calcul).** Elle ne change
ni `predict.py` ni la carte servie. Toute modification de l'affichage décidée après lecture du
résultat sera soumise au tuteur avant d'en tirer une conclusion.

## Pourquoi

La seconde planche de `--explain` (segmentation par case, [plan](cartes_explain.md)) a été
validée sur des images **malades** seulement : IDRiD test, DDR et TJDR (9 images sans lésion
écartées, AUROC non définie). Le plan du 4 décembre le déclare comme limite (« non mesuré sur
des images sans lésion »).

Or la planche met toujours en cyan les **5 % de pixels** les plus probables de l'image
(`lesion_overlay`, règle relative). Sur un fond d'œil sain, elle affiche donc quand même des
taches. Question : les **probabilités** de la carte, elles, restent-elles basses sur une image
sans rétinopathie, au point de distinguer une image saine d'une image malade ?

## Données

**Messidor-2** (France ; 1 744 images gradables, notes adjudiquées), *externe indépendant* pour
la carte (apprise sur 54 images d'IDRiD) et hors du pré-entraînement de RETFound-Green. Déjà
utilisée pour le dépistage (score de la tête), **jamais pour la carte de lésions**.

- Sans rétinopathie : grade 0 (1 017 images).
- Rétinopathie certaine : grade ≥ 2 (457 images : modérée, sévère, proliférante).
- Grade 1 (270 images, microanévrismes seuls) : rapporté à part, sans critère. Les
  microanévrismes ne sont pas tranchés sur TJDR.

Patients : la liste officielle des paires (`messidor-2.csv`) regroupe les deux yeux d'un
examen ; le bootstrap tire les examens. Images presque identiques à une image d'IDRiD
(apprentissage de la carte ; cosinus des tokens moyens ≥ 0,999) retirées avant mesure et leur
nombre publié.

## Mesure (fixée avant calcul)

Chaîne servie, sans changement : `Predictor.patch_tokens` (RETFound-Green, 392 px,
`crop-mask`) puis `LesionCells` (`heads/lesions_green_cells.pt`, empreinte publiée). Cases
de la rétine : au moins la moitié des pixels de la case dans le masque `crop-mask`.

- **Score de l'image** : moyenne des probabilités des 5 % de cases de rétine les plus
  probables, c'est-à-dire ce que la planche met en cyan.
- Descriptifs : probabilité maximale ; part des cases de rétine à probabilité ≥ 0,5 ; part
  des images de grade 0 ayant au moins une case ≥ 0,5 ; quantiles du score par grade.

## Critère (fixé avant calcul)

- **Principal** : AUROC du score de l'image, grade ≥ 2 contre grade 0, IC à 95 % par bootstrap
  sur les examens (1 000 tirages, graine 42). **Critère atteint si la borne basse ≥ 0,80.**
- Sans critère : même AUROC pour grade 1 contre grade 0.

Passage unique : le résultat est écrit dans `results/carte_lesions_saines.json`, jamais
réécrit.

## Conséquences prévues

- **Dans tous les cas** : README, guide et carte du modèle disent que la planche met toujours
  5 % de l'image en cyan, même sur une image saine, et qu'elle ne se lit pas comme une
  détection de lésions.
- **Critère atteint** : les probabilités séparent images saines et malades. Je proposerai au
  tuteur, dans un plan à part, un affichage absolu (par exemple ne rien colorer sous un
  plancher), plancher choisi sur IDRiD, jamais sur Messidor-2. Rien ne change avant son
  accord.
- **Non atteint** : la carte ne dit rien de la présence de lésions ; elle ne sert qu'à
  localiser sur une image déjà jugée malade. Rien ne change dans `predict.py`.

## Biais et limites déclarés

- Le grade 0 n'exclut pas d'autres anomalies (drusen, cicatrices) que la carte pourrait
  marquer : ce ne sont pas des « fausses » alertes au sens strict.
- Messidor-2 vient d'un seul pays et de trois services ; un seul appareil par service.
- Le score de dépistage de la tête est déjà connu sur Messidor-2 ; la carte, elle, n'y a
  jamais été calculée.

## Résultat (passage unique du 9 décembre 2026)

`scripts/carte_lesions_saines.py`, résultat `results/carte_lesions_saines.json`. 1 744 images,
aucune presque identique à une image d'IDRiD.

| Comparaison | Score « 5 % en cyan » (principal) | Probabilité maximale (descriptif) | Part des cases ≥ 0,5 (descriptif) |
|---|---|---|---|
| Grade ≥ 2 (457) contre grade 0 (1 017) | **0,813 [0,784 ; 0,839]** | 0,846 [0,819 ; 0,869] | 0,815 [0,787 ; 0,840] |
| Grade 1 (270) contre grade 0, sans critère | 0,506 [0,464 ; 0,547] | 0,511 [0,471 ; 0,553] | 0,498 [0,460 ; 0,536] |

**Critère principal non atteint** (borne basse 0,784 < 0,80).

- Score médian par grade : 0,18 (grade 0), 0,19 (grade 1), 0,47 (grade 2), 0,97 (grade 3),
  0,90 (grade 4). 5 % des images de grade 0 dépassent 0,67.
- **53 % des images sans rétinopathie** ont au moins une case à probabilité ≥ 0,5.
- Grade 1 (microanévrismes seuls) : aucune séparation d'avec le grade 0, comme sur TJDR où les
  microanévrismes n'étaient pas tranchés.
- La probabilité maximale fait un peu mieux (borne basse 0,819), mais c'était un descriptif :
  la retenir après lecture serait un changement de méthode, à soumettre au tuteur avant toute
  conclusion. Elle n'est pas retenue.

**Conséquence prévue (critère non atteint)** : la carte ne dit pas si une image contient des
lésions ; elle sert à localiser sur une image déjà jugée malade. Elle s'allume nettement sur les
rétinopathies sévères et proliférantes, mais une image saine sur deux a au moins une case à 0,5
ou plus. Rien ne change dans `predict.py` ; README, guide et carte du modèle le disent.
