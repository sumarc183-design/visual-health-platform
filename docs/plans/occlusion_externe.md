# Plan : validation externe des cartes d'occlusion de `predict.py --explain`

**Statut : proposé le 3 décembre 2026, validé par le tuteur le 3 décembre 2026, avant tout calcul.** Suite de
la [localisation externe](localisation_externe.md) (2 décembre), qui a validé sur DDR la
segmentation par case, mais pas les cartes que `predict.py --explain` montre à
l'utilisateur.

## Pourquoi

`predict.py --explain` affiche une carte d'occlusion : les zones dont le masquage fait
baisser le score de rétinopathie. Ces cartes ne sont mesurées que sur IDRiD (81 images, un
centre) : avec Green, elles suivent les lésions au-delà de leur position typique (AUROC au
pixel 0,657, écart à la position +0,083 [+0,055 ; +0,110]) ; avec RETFound, pas mieux que la
position. La mesure du 2 décembre sur DDR portait sur une autre méthode (régression par case
sur les tokens), que `predict.py` n'utilise pas. Le README dit donc encore que les cartes de
`--explain` n'ont pas de validation externe.

Question : sur un second centre, les cartes de `--explain` (Green, tête servie) suivent-elles
encore les lésions au-delà de leur seule position ?

## Méthode (fixée avant calcul)

1. **Base** : les 757 images de DDR avec masques de lésions (EX, HE, MA, SE), déjà sur le
   poste depuis le 2 décembre ; aucun téléchargement. Aucune image liée à IDRiD et aucune
   paire de quasi-doublons (constaté le 2 décembre, cosinus ≥ 0,999).
2. **Cartes identiques à `predict.py --explain`** : Green, tête RFMiD servie (jamais
   entraînée sur DDR ni sur IDRiD), logit de rétinopathie, même prétraitement `crop-mask`,
   même occlusion (carré de 32 px, pas de 16 px). Calcul par la fonction appelée par
   `predict.py`, sur ce PC (CPU, torch 2.15) : ce sont les cartes que l'utilisateur verrait.
   Contrôle avant calcul : sur les 3 images IDRiD du contrôle archivé, écart ≤ 10⁻³ avec
   [`predict_check_explain.json`](../../results/predict_check_explain.json).
3. **Mesure, identique à IDRiD** : pour chaque image, AUROC au pixel de la carte contre
   l'union des lésions (MA, HE, EX, SE), sur la rétine. **Référence de position** : la carte
   moyenne des **autres** images de DDR, comme sur IDRiD. Écart apparié Green − position.
4. Images sans aucune lésion annotée : l'AUROC n'y est pas définie ; elles sont exclues et
   leur nombre est publié.
5. IC à 95 % par bootstrap sur les images (1 000 tirages, graine 42). DDR ne fournit pas
   d'identifiant patient : regroupement par image, comme le 2 décembre.

## Critères (fixés avant calcul)

- **Principal** (Green, union des lésions) : les cartes de `--explain` sont jugées
  **validées sur un second centre** si la borne basse de l'IC de l'écart Green − position
  dépasse 0 (même lecture que sur IDRiD).
- **Secondaires, descriptifs** : même mesure par type de lésion ; enrichissement dans les 5 %
  de pixels de plus fort score (ce que la planche de `--explain` montre en cyan) ; RETFound,
  aveugle à DDR, en contrôle du pré-entraînement de Green.

## Biais et limites déclarés à l'avance

- DDR fait partie du pré-entraînement de Green (images sans masques) : mesure non aveugle
  pour Green ; RETFound sert de contrôle.
- DDR n'a pas de masque du disque optique : le contrôle « les cartes évitent le disque »
  mesuré sur IDRiD n'est pas refait.
- Les carrés d'occlusion couvrent environ 1/7 de l'image : la carte ne peut pas suivre une
  lésion minuscule ; une AUROC modeste est attendue, comme sur IDRiD (0,66).
- Mesure sur la rétinopathie seulement ; rien pour les autres maladies ni pour la peau.

## Conséquences prévues

- **Critère atteint** : le README, la docstring de `predict.py` et le guide disent que les
  cartes de `--explain` suivent les lésions au-delà de leur position sur un second centre,
  avec les chiffres ; elles restent une aide visuelle, pas une segmentation.
- **Critère non atteint** : la limite actuelle reste (« pas de validation externe ») et le
  chiffre de DDR y est ajouté.
- Aucune image, aucun masque ni aucune carte n'est versionné (licence CC BY-NC-SA, partage
  dans les mêmes conditions) ; seuls des totaux sont publiés.

## Prérequis

- Validation du plan par le tuteur (faite le 3 décembre).
- Script et test écrits et commités avant le calcul ; passage unique, le rapport existant
  n'est jamais écrasé.
- Calcul, mesuré le 3 décembre sur une image Messidor-2 : environ 30 s par carte pour Green
  sur ce PC (41 s chargement compris), soit environ 6 h pour 757 images ; 142 s pour RETFound
  (ViT-L), soit environ 30 h. *Correction du 3 décembre, après validation et avant tout
  calcul : la version validée annonçait « une nuit » pour les deux modèles, ce qui
  sous-estimait RETFound.* D'où un partage, décidé le 3 décembre avant tout calcul :
  **Green**, qui porte le critère principal, est calculé sur ce PC (CPU) comme prévu ;
  **RETFound**, contrôle descriptif, sur un GPU Kaggle (T4), avec le même code
  (`--device cuda`, notebook `notebooks/kaggle_occlusion_retfound.ipynb`). Les cartes IDRiD de
  référence avaient elles aussi été calculées sur GPU, et `--explain` sur CPU les redonne à
  1,9×10⁻⁵ près. Chaque fichier de cartes enregistre l'empreinte des 757 images ; l'analyse
  refuse des cartes calculées sur d'autres images. Méthode et critères inchangés ; l'analyse,
  passage unique, attend les deux modèles. Aucun commit le soir ni le week-end.
- *Correction du 4 décembre, avant tout résultat :* le premier lancement de l'analyse s'est
  arrêté sur une erreur, sans rien écrire ni afficher. Les masques de DDR sont des fractions de
  couverture (0 à 1) ; le script ne les binarisait pas. Il applique désormais la règle de
  l'analyse IDRiD (pixel de lésion si couverture > 0), comme le prévoit le point 3 de la méthode.
  Méthode, critères et cartes sont inchangés ; l'analyse est relancée une seule fois.
- Contrôle de reproduction refait le 3 décembre avant le calcul : `predict.py --explain`
  redonne les cartes archivées d'IDRiD (3 images, écart maximal 1,9×10⁻⁵).

## Résultat (passage unique du 4 décembre 2026)

Calculé une seule fois le 4 décembre, après la correction déclarée plus haut (code au commit
46f4ce5 ; [rapport](../../results/occlusion_externe.json)). Cartes : Green sur ce PC (CPU),
RETFound sur GPU Kaggle ; empreinte des 757 images vérifiée pour les deux. Aucune image sans
lésion : les 757 images entrent dans le critère principal.

| Union des lésions (757 images) | AUROC au pixel | Écart à la position | Enrichissement 5 % |
|---|---|---|---|
| **Green** | **0,673** [0,662 ; 0,685] | **+0,123 [+0,111 ; +0,136]** | ×4,3 [4,0 ; 4,7] |
| RETFound (contrôle) | 0,553 [0,543 ; 0,565] | +0,016 [+0,005 ; +0,026] | ×1,2 [1,1 ; 1,4] |

Écart apparié Green − RETFound : +0,120 [+0,105 ; +0,134].

Par type de lésion (descriptif), écart Green − position : microanévrismes +0,064
[+0,050 ; +0,079] (570 images), hémorragies +0,169 [+0,154 ; +0,186] (601), exsudats durs
+0,139 [+0,120 ; +0,159] (485), exsudats mous +0,181 [+0,148 ; +0,216] (238). RETFound :
−0,015 à +0,036 selon la lésion, sauf exsudats mous (+0,135).

- **Critère principal atteint** : borne basse +0,111 > 0. Sur un second centre, les cartes de
  `--explain` (Green) suivent les lésions au-delà de leur seule position, avec un accord
  modeste (AUROC 0,67), du même ordre que sur IDRiD (0,657, écart +0,083).
- **Lecture limitée par le pré-entraînement** : DDR fait partie du pré-entraînement de Green.
  RETFound, aveugle à DDR, ne dépasse presque pas la position ; il ne permet donc pas de
  séparer ce que Green localise de ce qu'il a vu en pré-entraînement. La seule mesure aveugle
  pour Green reste IDRiD.
- Conséquence appliquée comme prévu : README, docstring de `predict.py` et guide mis à jour ;
  les cartes restent une aide visuelle, pas une segmentation.
