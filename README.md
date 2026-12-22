# Visual Health Platform

[![CI](https://github.com/sumarc183-design/visual-health-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/sumarc183-design/visual-health-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://docs.astral.sh/ruff/)
[![Licence : CC BY-NC 4.0](https://img.shields.io/badge/licence-CC%20BY--NC%204.0-lightgrey)](LICENSE)
[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sumarc183-design/visual-health-platform/blob/main/notebooks/colab_baseline_retfound.ipynb)

Pipeline de recherche sur deux types d'images médicales : les **photos de fond d'œil**
([RETFound](https://github.com/rmaphoh/RETFound_MAE),
[RETFound-Green](https://github.com/justinengelmann/RETFound_Green)) et les **images de
dermoscopie** ([PanDerm](https://github.com/SiyuanYan1/PanDerm)). Les modèles de fondation
restent figés, avec des têtes linéaires par-dessus. Le pipeline comprend un contrôle
qualité, des seuils par maladie et des cartes des zones utilisées par le modèle. Chaque
confirmation suit un plan fixé avant calcul, avec des intervalles de confiance par patient.
**Pas un dispositif médical, sans validation clinique ; usage non commercial**
([CC BY-NC 4.0](LICENSE)).

> *In English:* a research pipeline for retinal fundus photographs (RETFound,
> RETFound-Green) and dermoscopy images (PanDerm), built on frozen foundation models with
> linear heads: quality control, per-disease thresholds, diabetic retinopathy screening,
> occlusion maps, and external confirmations on datasets checked against the models' training
> and pre-training data, with analysis plans fixed before computation. Several confirmations
> failed: the screening threshold did not transfer to Morocco or Japan, and glaucoma stayed
> below its criterion on two sites. On Japanese data, a conventional network fully retrained on
> public images outperformed the screening head (AUROC 0.906 vs 0.803), and its specificity is well
> below published figures of authorised products. Not a medical device; non-commercial use only;
> the documentation is in French.

## En bref

État au 21 décembre 2026 (version 1.6.0).

**Accès rapide** : [résultats](#résultats) · [essayer en local](#démarrage-rapide) ·
[fiche partenaires (*English summary*)](docs/PARTNERS.md) · [note J90](docs/NOTE_SYNTHESE_J90.md)

Trois maladies passent par le même socle : rétinopathie diabétique, lésions de la peau en
dermoscopie et glaucome (3e indication retenue le 11 décembre, en démonstration de modularité).

- **Dépistage de la rétinopathie diabétique** (`--dr-screening`, Green). Sur trois bases
  externes, il repère 83 % (Messidor-2), 95 % (IDRiD, sans les 43 images communes avec
  l'entraînement) et 95 % (DeepDRiD) des rétinopathies. En contrepartie, environ **une image sans rétinopathie sur deux
  déclenche une fausse alerte** (spécificité par image 0,41 à 0,49). L'option
  `--patient-eyes` décide par patient (deux yeux) : sur DeepDRiD, spécificité 0,577 contre
  0,239 et sensibilité 0,917 ; sur Messidor-2, borne basse de la sensibilité 0,779.
  **Sur FDR26 (Maroc, 7 décembre, quatrième base), le seuil ne se transpose pas** :
  sensibilité 0,621 [0,598 ; 0,644], spécificité 0,82, critère non atteint. Le seuil doit
  être vérifié sur chaque nouveau site ([plan et résultat](docs/plans/fdr26.md)). **Recalé sur
  la moitié des patients de FDR26, il tient sur l'autre moitié** : sensibilité 0,874
  [0,853 ; 0,895], spécificité 0,37. Sur ce site, une centaine de patients annotés donne déjà un ordre de
  grandeur suffisant ([adaptation au site](docs/plans/adaptation_fdr26.md)). **Sur Jichi (Japon, 17 décembre,
  cinquième base), critère non atteint non plus** : sensibilité 0,758 [0,735 ; 0,780], spécificité 0,666. Les
  formes avancées sont repérées à 94 %, les oublis sont surtout des formes simples. Un seuil local remonte la
  sensibilité à 0,904 par patient, avec plus de fausses alertes ; le recalage des probabilités, lui, fonctionne
  (ECE 0,103 → 0,032, [plan et résultat](docs/plans/jichi.md)).
- **Face à un modèle classique, sur Jichi (20 décembre) : pas de supériorité, le contraire.**
  Un ConvNeXt-Tiny réentraîné sur EyePACS classe mieux que le dépistage servi (AUROC 0,906 contre
  0,803, écart −0,103 [−0,127 ; −0,081]), et mieux encore une fois adapté avec 50 à tous les
  patients du centre (0,905 à 0,922). À sensibilité 0,90, il donne 22 fausses alertes pour 100
  examens, contre 38. Aucun écart démontré face à DINOv2-B figé (0,810)
  ([plan et résultat](docs/plans/valeur_ajoutee.md)).
- **Green ou RETFound** : Green est meilleur sur trois bases sur quatre, les trois indépendantes
  (Messidor-2 **+0,080 [+0,048 ; +0,111]**, DeepDRiD **+0,035 [+0,017 ; +0,056]**, FDR26
  **+0,073 [+0,046 ; +0,101]** d'AUROC)
  et sans gain démontré sur IDRiD (intervalle incluant zéro, ce qui ne prouve pas une
  égalité). DDR n'est pas retenu comme preuve, car il fait partie du pré-entraînement de
  Green.
- **Peau, aide en dermoscopie** (`--skin`, PanDerm). AUROC du mélanome :
  - **0,947 [0,930 ; 0,962]** sur DERM12345 (Turquie, base externe) ;
  - 0,811 sur ISIC 2020, sous le critère fixé (≥ 0,80 pour la borne basse).

  Usage limité à la dermoscopie (décision du 2 décembre) : sur des photos de smartphone
  (PAD-UFES-20), l'AUROC « cancer » tombe à 0,594, et le routeur ne sait pas les distinguer
  d'une dermoscopie. `--skin` exige donc la déclaration `--dermoscopie` ; le seuil du
  mélanome est figé. L'option
  `--review-band` signale les scores de mélanome proches du seuil, « à revoir » : sur
  MILK10k, 6,4 % des lésions (336 sur 5 240, score à moins de 0,2524 du seuil en logit), et hors de cette zone sensibilité 0,829 contre 0,802.
- **Multi-pathologies** : AUROC macro de **0,846 sur RFMiD** (27 maladies scorées sur 28, une
  absente du test) et **0,848 sur ODIR**, avec une tête linéaire sur RETFound figé. Statut :
  *test interne* (même cohorte ; hold-out ODIR constitué après les premières explorations).
- **Glaucome** (27 novembre, passage unique, tête apprise sur AIROGS) : AUROC **0,849
  [0,818 ; 0,880]** sur ODIR, critère atteint ; 0,828 [0,770 ; 0,886] sur PAPILA, critère
  secondaire non atteint, et le seuil ne s'y transpose pas (sensibilité 0,29). **Sur un second
  site, HYGD (Israël, 8 décembre), AUROC 0,764 [0,711 ; 0,813], critère non atteint**. Seuil
  recalé sur le site : sensibilité 0,87 sur PAPILA et 0,90 sur HYGD, mais spécificité 0,44 et 0,36
  ([PAPILA](docs/plans/adaptation_papila.md), [HYGD](docs/plans/glaucome_hygd.md)). **Sur Chákṣu (Inde, 1 345 images, avis d'experts sur photo),
  AUROC 0,650 [0,604 ; 0,694]** ; une tête v2 apprise sur quatre bases n'y fait pas mieux (0,650
  [0,612 ; 0,695]) et n'est pas retenue ([plan et résultat](docs/plans/glaucome_v2.md)). Depuis le 7 décembre,
  **3e indication branchée sur le socle** : `predict.py --glaucoma` (démonstration locale) sert
  la tête du 27 novembre telle quelle, sans réentraînement ; elle n'est pas distribuée (clause
  « pas de modification » d'AIROGS) et se construit sur le poste avec
  `scripts/save_glaucoma_head.py` ([plan et résultat](docs/plans/glaucome.md)).
- **Relecture par un dermatologue** (30 novembre, 20 cas en aveugle) : mélanome envisagé pour
  9 mélanomes sur 10, mais aussi pour 5 autres lésions sur 10, et aucune conclusion possible sur
  l'image seule pour les 20 cas. Relecture exploratoire d'un seul lecteur, qui sert à la
  formulation des messages, pas à mesurer le modèle ni la zone « à revoir » ; message de la zone « à revoir » et limite d'usage réécrits d'après ses
  remarques ([résultat](docs/plans/relecture_dermatologue.md#résultat-lecture-du-30-novembre-2026)).
- **Localisation hors IDRiD** (2 décembre, passage unique) : sur 757 images de DDR, la
  segmentation par case de Green repère les exsudats durs (AP **0,447** contre 0,027 pour la
  position seule), critère atteint ([plan et résultat](docs/plans/localisation_externe.md)).
  Le 4 décembre, les cartes d'occlusion de `--explain` (Green) suivent elles aussi les
  lésions au-delà de leur position sur DDR : AUROC au pixel **0,673**, écart à la position
  **+0,123 [+0,111 ; +0,136]**, critère atteint. Mesure non aveugle (DDR est dans le
  pré-entraînement de Green), accord modeste ([plan et résultat](docs/plans/occlusion_externe.md)).
  Une seconde planche de `--explain` (segmentation par case) suit beaucoup mieux les lésions :
  AUROC au pixel **0,859** sur IDRiD test et **0,855** sur DDR, contre 0,657 et 0,673 pour
  l'occlusion, critère atteint ([plan et résultat](docs/plans/cartes_explain.md)). Ces chiffres
  sont ceux de la v1. **La carte servie depuis le 10 décembre est la v2** : elle détecte mieux les
  rétinopathies modérées ou plus sur FDR26 (AUROC **0,870** contre 0,851, écart +0,019
  [+0,009 ; +0,028]) et localise un peu moins bien sur TJDR (0,821 contre 0,835). Elle ne voit pas
  les stades légers et ne colore rien sur 31 % des rétinopathies modérées ou plus : **une carte
  sans couleur ne veut pas dire œil sain** ([résultat](docs/plans/carte_lesions_v1_v2_fdr26.md)).
- **Qualité d'image** : un détecteur appris (DINOv2-B) atteint sur DDR son critère pour les
  images non gradables (borne basse ≥ 0,70 ; AUROC **0,803 [0,787 ; 0,820]**). Une alerte sur quatre seulement est une
  vraie image inexploitable. Depuis le 25 novembre, il est disponible dans `predict.py` en
  simple avertissement (`--quality-warning`, jamais de rejet) ([détails](docs/QUALITE_EXPOSITION.md)).

[![Occlusion de RETFound et de RETFound-Green comparée aux masques d'experts, sur quatre images tirées au hasard](results/localization_examples.png)](#localisation-des-lésions)

*Quatre images IDRiD tirées au hasard. De gauche à droite : l'image, les masques
d'experts (disque optique en cyan), puis les zones dont le masquage fait chuter le
score de RETFound et de RETFound-Green.*

**Limites** : projet de recherche, sans validation clinique. Les seuils choisis
sur une base se transfèrent mal à une autre ; les résultats dépendent des
maladies, des données et du protocole. La carte des lésions de
`predict.py --explain` est approximative (cases, pas contours) et n'est pas un diagnostic. Tête peau : validée sur des images de dermoscopie seulement, pas sur des photos cliniques ou de smartphone. Sur des photos de smartphone (PAD-UFES-20, 2 298 photos), la tête peau repère mal les cancers : AUROC 0,594 [0,567 ; 0,622], contre 0,924 pour une tête apprise sur ces photos ([résultat du 30 novembre](docs/plans/photos_cliniques.md#résultat-passage-unique-du-30-novembre-2026)). Mélanome moins bien classé chez les patients de 40 ans ou moins : AUROC 0,764 contre 0,900 pour les autres patients sur MILK10k (52 mélanomes ; écart −0,136 [−0,221 ; −0,062]), 0,872 contre 0,916 sur ISIC 2019 (227 mélanomes ; −0,043 [−0,070 ; −0,017]). Sur peau plus foncée (classes 0 à 2 de `skin_tone_class`, une estimation fournie avec MILK10k, pas un phototype mesuré) : 0,793 contre 0,897 (137 mélanomes ; −0,103 [−0,149 ; −0,058]). Peau très foncée (DDI, photos cliniques, phototypes V-VI) : évaluée sur 207 images dont 48 malignes, sans écart démontré avec les phototypes I-II (AUROC malin contre bénin 0,570 [0,471 ; 0,665] contre 0,543 [0,458 ; 0,636] ; écart +0,028 [−0,110 ; +0,162], IC large). Sur ces photos cliniques, la tête classe à peine mieux que le hasard dans tous les groupes (0,583 [0,532 ; 0,634]) : la dermoscopie sur peau très foncée reste non évaluée ([résultat du 30 novembre](docs/plans/photos_cliniques.md#résultat-passage-unique-du-30-novembre-2026)) ; [sous-groupes](docs/plans/sous_groupes_phototypes.md#résultat-passage-unique-du-26-novembre-2026). Une tête apprise sur des photos de smartphone (PAD-UFES-20) ne se transpose pas non plus aux photos cliniques de DDI (AUROC 0,641 [0,593 ; 0,691], critère non atteint ; [résultat du 1er décembre](docs/plans/tete_photo.md#résultat-passage-unique-du-1er-décembre-2026)).
Rétinopathie : hors du site d'apprentissage, le score est mal calibré (ECE 0,11 à 0,12 sur
DeepDRiD et Messidor-2) et ne doit pas être lu comme une probabilité
([score de confiance](docs/plans/score_de_confiance.md#résultat-passage-unique-du-26-novembre-2026)).

[Résultats détaillés](#résultats) · [Explicabilité](#explicabilité) ·
[Localisation IDRiD](#localisation-des-lésions) ·
[Décisions et calibration](#décisions-et-calibration) · [Guide](docs/GUIDE.md)

## Démarrage rapide

**Sans poids ni compte** : la suite de tests (images synthétiques) tourne sur un simple PC
([guide](docs/guide/installation.md)).

**Reproduction complète dans Colab** (avancé : accès Hugging Face et plusieurs Go de poids) :
ouvrir le [notebook Colab](https://colab.research.google.com/github/sumarc183-design/visual-health-platform/blob/main/notebooks/colab_baseline_retfound.ipynb),
choisir un GPU T4, ajouter `HF_TOKEN` aux Secrets Colab, puis exécuter les cellules.

**En local, avec les poids, la tête et les seuils préparés** :

```bash
python predict.py mon_fond_d_oeil.jpg --head heads/rfmid_green_head.pt \
    --checkpoint third_party/retfound_green/retfoundgreen_statedict.pth \
    --thresholds results/decision_rfmid_green.json --policy f1
```

Dépistage de la rétinopathie diabétique (tête Green RFMiD + EyePACS, seuil « sensibilité ») :

```bash
python predict.py mon_fond_d_oeil.jpg --dr-screening
# option : une décision par patient à partir des deux yeux (G : gauche, D : droit)
python predict.py og.jpg od.jpg --dr-screening --patient-eyes G D
# option : probabilité recalée sur un site, apprise sur ses patients annotés (au moins 50)
python scripts/recaler_site.py --predictions site/pred.json --labels site/etiquettes.csv \
    --site "Centre X" --out site/recalage.json
python predict.py mon_fond_d_oeil.jpg --dr-screening --site-calibration site/recalage.json
```

Le recalage rend le score lisible comme une probabilité sur ce site (ECE sous 0,05 sur DeepDRiD,
IDRiD et Jichi, pas sur Messidor-2) ; il ne change aucune décision
([guide](docs/guide/prediction.md#probabilité-recalée-sur-un-site)).

Sur trois bases externes : 83 % des rétinopathies repérées sur Messidor-2,
95 % sur DeepDRiD et 95 % sur IDRiD (473 images, 43 communes avec l'entraînement retirées), au prix d'environ une fausse alerte pour deux
images sans rétinopathie (spécificité par image 0,41 à 0,49).

Green est le modèle par défaut depuis le 12 novembre (décision du tuteur), confirmé sur
trois bases sur quatre, les trois indépendantes (Messidor-2, DeepDRiD, FDR26) ; RETFound reste disponible
(`heads/odir_crop-mask_head.pt`, meilleur sur la DMLA).

Peau, aide en dermoscopie (tête PanDerm servie depuis le 20 novembre, seuil
« sensibilité ») :

```bash
python predict.py ma_dermoscopie.jpg --skin --dermoscopie
```

Depuis le 2 décembre, `--skin` exige `--dermoscopie` (« image prise avec un dermatoscope ») :
la tête n'est validée qu'en dermoscopie, et le routeur ne distingue pas une photo de peau
ordinaire d'une dermoscopie ; sans la déclaration, la prédiction est refusée
([plan](docs/plans/declaration_dermoscopie.md)). Dans la démo, une case à cocher joue ce rôle.

Sur DERM12345 (Turquie, base externe) : 92 % des mélanomes repérés, spécificité 0,80.
Pas un outil de dépistage : sur ISIC 2020, la moitié des mélanomes seulement.

Installation, préparation des données, entraînement des têtes et exemple Green :
[guide d'utilisation](docs/GUIDE.md). Deux niveaux : les tests (scénarios synthétiques) tournent et la page
de démo se charge sans aucun poids ; une prédiction réelle demande les poids des modèles
figés (RETFound, RETFound-Green, PanDerm), **non inclus** dans le dépôt (licences de leurs
auteurs), à placer sous `third_party/`. Les têtes servies (`heads/*.pt`) et leurs seuils
(`results/decision_*.json`) **sont** dans Git, avec leurs empreintes vérifiées au chargement.

## Parcours actuel

```mermaid
flowchart LR
    A[Photo de fond d'œil] --> B[Contrôle qualité<br/>flou, résolution]
    B --> C[Recadrage et masque<br/>selon la tête]
    C --> D[RETFound ou RETFound-Green<br/>modèle figé]
    D --> E[Tête multi-label]
    E --> F[Scores du modèle et seuils<br/>par maladie]
    F --> G[Résultat de recherche]
    E -.-> H[Analyses séparées<br/>occlusion et localisation IDRiD]
```

`predict.py` choisit le backbone et le prétraitement enregistrés dans la tête.
Le contrôle qualité peut signaler ou refuser une image. `--explain` enregistre la carte
d'occlusion des maladies positives et, avec Green, une seconde planche des lésions probables ; la mesure de localisation sur IDRiD reste un script
séparé. La peau suit le même parcours avec PanDerm (`--skin`). Le fine-tuning est
un parcours expérimental séparé. Grad-CAM reste disponible pour comparaison.

## Résultats

**Statut de preuve** (audit du 7 décembre) : chaque résultat est l'un des quatre.
*Développement* : a servi à choisir modèles ou seuils. *Test interne* : partie réservée de
la même cohorte. *Externe exposé* : autre cohorte, mais vue en pré-entraînement par le
modèle figé ou lors de réglages antérieurs (DDR pour Green). *Externe indépendant* : autre
cohorte, provenance vérifiée (Messidor-2, DeepDRiD, FDR26 et Jichi au seuil servi, TJDR). **IDRiD
gradation : base externe**, 473 images après retrait de 43 images communes avec l'entraînement,
résultats inchangés, même ville que RFMiD ([détail](#idrid-doublons)).
Un seuil recalé sur une partie d'un site puis testé sur ses autres patients est une *adaptation
locale*, pas une preuve externe indépendante. S'y ajoute
*exploratoire* quand la mesure ou le sous-groupe a été choisi après lecture. Le score affiché
par `predict.py` et la démo est la sortie du modèle, non calibrée sur un nouveau site : ce
n'est pas un risque individuel.

### Face à l'existant (dépistage de la rétinopathie)

Ce que le projet a mesuré face aux solutions existantes, sans en forcer la lecture. **Conclusion :
aucune supériorité démontrée ; le point faible est le nombre de fausses alertes.**

| Comparaison | Données | Notre dépistage | Existant | Lecture |
|---|---|---|---|---|
| Modèle classique réentraîné (ConvNeXt-Tiny, EyePACS), passage unique du 20 déc. | Jichi, 1 370 patients, même moitié « test » | AUROC 0,803 [0,777 ; 0,829] ; 37,9 fausses alertes pour 100 examens à sensibilité 0,90 | AUROC 0,906 [0,888 ; 0,924] ; 22,2 fausses alertes | **Inférieur** : écart −0,103 [−0,127 ; −0,081] |
| Même modèle adapté au centre (50 à tous les patients de la moitié « réglage ») | Jichi, idem | idem | AUROC 0,905 à 0,922 ; 16,1 à 21,7 fausses alertes | **Inférieur** dès 50 patients |
| Grand modèle généraliste figé (DINOv2-B, tête linéaire) | Jichi, idem | idem | AUROC 0,810 [0,782 ; 0,835] | Aucun écart démontré (−0,006 [−0,026 ; +0,012]) |
| Systèmes autorisés (IDx-DR, EyeArt, Medios), sur leur critère, rétinopathie à adresser, exploratoire | Messidor-2, DeepDRiD, FDR26, Jichi, contre leurs études publiées | Sensibilité 0,94 à 0,98 (0,79 au Maroc) ; spécificité 0,43 à 0,62 | Sensibilité 0,87 à 1,0 ; spécificité 0,85 à 0,91 | Sensibilité du même ordre, **spécificité loin derrière** ; pas une comparaison directe (autres patients) |

Plans et résultats : [modèle classique](docs/plans/valeur_ajoutee.md),
[systèmes autorisés](docs/plans/comparaison_existant.md). Ce que le socle apporte aujourd'hui est
la modularité (plusieurs maladies sur une même chaîne) et la transparence des résultats, pas une
meilleure précision.

Backbone `RETFound_mae_natureCFP` figé, tête linéaire multi-label (30 epochs,
graine 42), images 224×224, prétraitement `crop-mask` (recadrage sur la
rétine + masque commun), GPU T4 (Colab ou Kaggle). Entre crochets : IC à
95 % par bootstrap, sur les patients pour ODIR, sur les images pour RFMiD
(qui ne fournit pas d'identifiant patient).

| Date | Données | Classes | Split | Validation | **Test** |
|---|---|---|---|---|---|
| 2026-11-04 | RFMiD | 28 (27 en test, PTCR absent) | officiels (1 920 / 640 / 640) | 0,864 [0,840-0,891] | **0,846** [0,813-0,886] |
| 2026-11-04 | ODIR-5K, étiquettes par œil | 8 | par patient 70/15/15 (4 474 / 953 / 965) | 0,861 [0,841-0,880] | **0,848** [0,816-0,873] |

Le test n'a été lu qu'une fois par jeu, après le choix du prétraitement sur
la validation. Ses chiffres sont compatibles avec l'IC de la validation : rien
n'indique un optimisme marqué de la validation, sans que cela le prouve.
Le test ODIR est un hold-out constitué le 3 novembre, **après** les premières
explorations : il est disjoint du train actuel (par patient), mais ses images
faisaient partie du train des runs antérieurs (split 85/15). Une confirmation
indépendante demandera des données externes.

**Choix du prétraitement**, par différence d'AUROC appariée sur les mêmes
images de validation (`scripts/compare_predictions.py`,
[RFMiD](results/compare_rfmid_val.json), [ODIR](results/compare_odir_val.json)) :

| | `none` (redimensionnement direct) | `crop-mask` | Différence [IC 95 %] |
|---|---|---|---|
| RFMiD | 0,858 | 0,864 | +0,006 [−0,005 ; +0,021], non significative |
| ODIR | 0,840 | 0,861 | **+0,020 [+0,011 ; +0,030]** |
| ODIR, DMLA | 0,857 | 0,900 | **+0,043 [+0,001 ; +0,092]** |

`crop-mask` ne coûte rien sur RFMiD et gagne sur toutes les classes d'ODIR
(significativement pour Normal, Diabète, Glaucome et DMLA), tout en
réduisant nettement le raccourci d'acquisition sur les exemples examinés
(voir [Explicabilité](#explicabilité)).

**Fine-tuning partiel** (5 novembre ; 4 derniers blocs du ViT + tête,
augmentations de couleur et de géométrie, configuration fixée à l'avance ;
[script](scripts/finetune_retfound.py), [analyse](scripts/finetune_analysis.py),
[résultats](results/finetune_analysis.json)). Différences appariées avec la
tête linéaire, sur les mêmes images :

| | Tête linéaire | Fine-tuning partiel | Différence [IC 95 %] |
|---|---|---|---|
| RFMiD, validation | 0,864 | 0,893 | **+0,029 [+0,011 ; +0,047]** |
| RFMiD, test (lu une fois) | 0,846 | 0,873 | **+0,026 [+0,014 ; +0,041]** |
| APTOS, AUROC globale (RD) | 0,827 | 0,974 | +0,148 [+0,135 ; +0,160] |
| APTOS, à format égal (RD) | 0,941 | 0,929 | −0,012 [−0,026 ; +0,002] |

Le gain sur RFMiD est net. Sur APTOS (jamais vu à l'entraînement), le gain
global vient **entièrement** des comparaisons entre formats d'image : à
format égal, aucun gain. Dans APTOS, le format est fortement lié au
diagnostic : le fine-tuning a supprimé le décalage de scores entre formats
(écart globale − format égal : −0,114 → +0,046), mais ces données ne
permettent pas de dire s'il reconnaît mieux la maladie ou s'il s'appuie sur
des indices liés à l'acquisition. **EyePACS tranche** (second run, mêmes
réglages, validation 0,894, [résultats](results/finetune_eyepacs_analysis.json)) :
0,650 contre 0,661 pour la tête linéaire, soit −0,012 [−0,031 ; +0,006], et
0,665 contre 0,680 à format égal. **Le fine-tuning n'améliore pas la
généralisation externe.** Bootstrap par
groupes de doublons ; à format égal, 5 % seulement des paires malade/sain
sont comparables.

**RETFound-Green** (6 novembre ; 21,8 millions de paramètres contre 303,
392 px contre 224, même `crop-mask`, même tête, différences appariées ;
[script](scripts/green_analysis.py), [résultats](results/green_analysis.json)) :

| | RETFound | RETFound-Green | Différence [IC 95 %] |
|---|---|---|---|
| RFMiD, validation | 0,864 | 0,889 | +0,025 [−0,005 ; +0,045] |
| RFMiD, test (lu une fois) | 0,846 | 0,871 | +0,025 [−0,001 ; +0,048] |
| **EyePACS, tête RFMiD** (RD) | 0,661 | **0,726** | **+0,065 [+0,043 ; +0,085]** |
| EyePACS, à format égal | 0,680 | 0,746 | +0,066 [+0,041 ; +0,089] |
| EyePACS, à adresser (stade ≥ 2) | 0,690 | 0,789 | non calculée |
| EyePACS, tête entraînée dans la base | 0,785 | 0,786 | +0,001 [−0,018 ; +0,019] |
| APTOS, tête RFMiD (RD) | 0,827 | 0,958 | +0,131 [+0,119 ; +0,143] |
| APTOS, à format égal | 0,941 | 0,976 | +0,035 [+0,023 ; +0,049] |
| Sensibilité au seuil « dépistage », EyePACS (visée 0,90) | 0,02 | 0,13 | non calculée |
| Sensibilité au seuil « dépistage », APTOS (visée 0,90) | 0,51 | 0,76 | non calculée |

Green généralise nettement mieux, à la différence du fine-tuning, y compris à
format égal et sur EyePACS, que le pré-entraînement de RETFound inclut (pas
celui de Green). Sur RFMiD, le gain n'est pas démontré, et sur la DMLA le test
donne −0,065 [−0,107 ; −0,027]. Les seuils ne se transposent toujours pas :
sensibilité 0,13 sur EyePACS. Dans EyePACS, une tête linéaire entraînée dans la base
atteint 0,785 et 0,786 : cette limite n'est donc pas propre à RETFound, mais ce
n'est pas le plafond des embeddings, seulement la performance de cette sonde ;
la cause (images, annotations, tête linéaire) reste non établie.
**À résolution égale, l'avance de Green fond** (8 novembre ; Green en 224 px,
encodages de position interpolés ; [résultats](results/green_analysis_224.json)) :
EyePACS 0,680 contre 0,661, soit +0,019 [−0,001 ; +0,038] ; APTOS à format égal
+0,014 [−0,004 ; +0,030] ; test RFMiD +0,002. Aucun gain n'est démontré à 224 px :
l'avantage observé à 392 px tient donc en grande partie à la résolution, ou à une
perte due à l'adaptation, Green n'ayant pas été entraîné à 224 px.

**Confirmation sur DDR** (statut : *externe exposé* pour Green, qui l'a vue en
pré-entraînement, voir la correction du 13 novembre ci-dessous ; 12 novembre ; plan fixé le 11 avant tout calcul,
[script](scripts/confirmation_ddr.py), [résultats](results/confirmation_ddr.json)).
12 522 images gradables de DDR (Chine), jamais vues par le projet, chaque modèle à sa
résolution d'origine, têtes et seuils RFMiD inchangés :

| DDR | RETFound | RETFound-Green | Différence [IC 95 %] |
|---|---|---|---|
| **Toute rétinopathie, tête RFMiD** (critère) | 0,654 | **0,794** | **+0,139 [+0,130 ; +0,149]** |
| Idem, regroupement par heure de prise (9 320 groupes) | | | +0,139 [+0,118 ; +0,161] |
| À format égal | | | +0,154 [+0,142 ; +0,167] |
| À adresser (stade ≥ 2) | 0,668 | 0,811 | non calculée |
| Tête entraînée dans la base (5 plis groupés) | 0,938 | 0,938 | +0,000 [−0,004 ; +0,004] |
| Sensibilité au seuil « dépistage » (visée 0,90) | 0,10 | 0,27 | non calculée |

**⚠ Correction (13 novembre 2026) : DDR n'est pas externe pour Green.** D'après son
article (Engelmann et Bernabeu, *Nature Communications* 2025, méthodes et tableau S1),
RETFound-Green a été pré-entraîné, sans étiquettes, sur trois bases publiques : AIROGS
(sous-échantillon), **DDR en entier** et ODIR. RETFound ne l'a pas vue. La confirmation
sur DDR est donc biaisée en faveur de Green et ne compte plus comme confirmation
indépendante ; les mesures du dépistage sur DDR (`--dr-screening`) sont peut-être
optimistes. Restent valables : EyePACS (inclus dans le pré-entraînement de RETFound, pas
de Green : biais contre Green, qui gagne quand même) et APTOS (vu par aucun des deux, mais
format lié au diagnostic ; +0,035 à format égal). Une nouvelle confirmation sur une base
vue par aucun des deux modèles (IDRiD, Messidor-2 ou BRSET) est nécessaire.

**IDRiD, base externe absente des deux pré-entraînements** (13 nov., plan fixé avant tout embedding,
[script](scripts/confirmation_external.py), [résultats](results/confirmation_idrid.json) ;
516 images, Inde ; seconde confirmation, Messidor-2 étant la principale) :

| IDRiD | RETFound | RETFound-Green | Différence [IC 95 %] |
|---|---|---|---|
| Toute rétinopathie, tête RFMiD | 0,934 | 0,933 | **−0,001 [−0,017 ; +0,014]** |
| À adresser (stade ≥ 2) | 0,946 | 0,957 | non calculée |
| Dépistage `--dr-screening` : sensibilité | | **0,957 [0,934 ; 0,976]** | spécificité 0,48, VPP 0,79 |

Sur IDRiD, **Green ne fait pas mieux que RETFound** (critère non confirmé) ; le réglage
dépistage garde sa sensibilité (critère ≥ 0,80 atteint), avec la même spécificité
d'environ 0,5. Un premier calcul
avait donné les mêmes clés aux images d'apprentissage et de test d'IDRiD (mêmes noms) ;
il a été écarté avant correction (`eb65994`), sans changer la méthode.

<a id="idrid-doublons"></a>**Correction du 16 décembre : IDRiD, 473 images après
retrait de 43 images communes avec l'entraînement.** 43 de ses 516 images sont presque identiques (cosinus ≥ 0,999) à des images
d'entraînement de RFMiD. Les deux bases ont aussi des auteurs en commun, la même ville (Nanded,
Inde), un modèle d'appareil en commun (Kowa VX-10) et des périodes qui se recoupent : des patients
communs restent possibles parmi les autres images. Mesures refaites sur les scores archivés
([script](scripts/doublons_confirmations_retine.py),
[résultats](results/doublons_confirmations_retine.json)) :

| IDRiD | 516 images (publié) | Sans les 43 (473 images) |
|---|---|---|
| Sensibilité du dépistage | 0,957 [0,934 ; 0,976] | **0,952 [0,928 ; 0,975]** |
| Spécificité | 0,476 [0,407 ; 0,549] | 0,494 [0,419 ; 0,564] |
| Green − RETFound (AUROC) | −0,001 [−0,017 ; +0,014] | +0,004 [−0,012 ; +0,021] |

Les conclusions ne changent pas : critère de dépistage atteint, pas d'écart démontré entre les
deux modèles. Même contrôle sur Messidor-2, DeepDRiD et FDR26 : aucune image liée à RFMiD ni à
EyePACS.

**Messidor-2, confirmation principale** (16 nov., même plan,
[résultats](results/confirmation_messidor2.json) ; 1 744 images gradables, 874 examens
regroupés par patient, France, 2004-2010) :

| Messidor-2 | RETFound | RETFound-Green | Différence [IC 95 %] |
|---|---|---|---|
| Toute rétinopathie, tête RFMiD | 0,667 | 0,747 | **+0,080 [+0,048 ; +0,111]** |
| À adresser (stade ≥ 2) | 0,738 | 0,857 | non calculée |
| Dépistage `--dr-screening` : sensibilité | | **0,832 [0,802 ; 0,859]** | spécificité 0,41, VPP 0,50 ; à adresser 0,937 |

Les deux critères sont atteints : **Green fait mieux que RETFound sur une base vue par
aucun des deux** (le choix de Green par défaut repose désormais sur une confirmation
indépendante) et le réglage dépistage garde une sensibilité ≥ 0,80, de justesse (borne
basse 0,802), avec une spécificité faible (0,41). Les AUROC absolus sont bas : la tête
RFMiD transfère mal les stades légers de Messidor-2 ; au seuil RFMiD, Green ne détecte
que 36 % des rétinopathies (RETFound 12 %). IDRiD, plus petite, ne montrait pas
d'écart : la confirmation tient sur la base principale, pas sur les deux.

**DeepDRiD, troisième base** (20 nov., plan fixé avant tout embedding RETFound/Green,
`310ec9f`, [script](scripts/confirmation_deepdrid.py),
[résultats](results/confirmation_deepdrid.json) ; 2 000 images, 500 patients, Chine,
trois découpages officiels réunis, IC sur les patients ; base absente des deux
pré-entraînements, jamais utilisée pour la rétinopathie dans le projet) :

| DeepDRiD | RETFound | RETFound-Green | Différence [IC 95 %] |
|---|---|---|---|
| Toute rétinopathie, tête RFMiD | 0,851 | 0,886 | **+0,035 [+0,017 ; +0,056]** |
| À adresser (stade ≥ 2) | 0,852 | 0,911 | non calculée |
| Dépistage `--dr-screening` : sensibilité | | **0,946 [0,928 ; 0,961]** | spécificité 0,47 [0,43 ; 0,52], VPP 0,68 ; à adresser 0,981 |

Les deux critères sont atteints : **Green est, à cette date, confirmé sur deux bases
sur trois** (Messidor-2, DeepDRiD ; pas de gain démontré sur IDRiD ; FDR26 fait trois sur quatre le 7 décembre). Secondaire, sans critère : sur les
938 images jugées de qualité suffisante (327 patients), l'écart se réduit à +0,014
[−0,008 ; +0,039] ; l'avance de Green tient donc surtout aux images de mauvaise qualité
(53 % de la base). Le dépistage garde sa sensibilité (0,950) avec la même spécificité
faible (0,45).

**Ce que coûte le dépistage, pour 100 examens** (7 décembre, présentation dérivée des
résultats déjà publiés, [rapport](results/dr_screening_patient.json) ; décision par patient,
deux yeux, `--patient-eyes` ; statut *externe indépendant*, unité : l'examen = un patient) :

| Base | Examens (prévalence) | Alertes | dont fausses alertes | Rétinopathies ratées | dont à adresser ratées |
|---|---|---|---|---|---|
| Messidor-2 (France) | 874 (48 %) | 68 | 29 | 9,0 | 1,9 |
| DeepDRiD (Chine) | 500 (67 %) | 76 | 14 | 5,6 | 1,0 |

Ces nombres dépendent de la prévalence de chaque base, bien plus forte qu'en dépistage réel.
Indépendants de la prévalence : sur 100 examens **sans** rétinopathie, 56 (Messidor-2) et
42 (DeepDRiD) déclenchent une fausse alerte ; sur 100 examens **avec** rétinopathie, 19 et
8 sont ratés. Images non évaluables : non mesurées par notre contrôle qualité sur ces bases
(Messidor-2 : 4 images non gradables écartées par les experts ; DeepDRiD : 53 % d'images
jugées de qualité insuffisante par les experts, gardées dans la mesure).

*Contrôle exploratoire des formats* (16 nov., sans critère, plan écrit avant le calcul,
[script](scripts/messidor_format_check.py), [résultats](results/messidor_format_check.json)) :
Messidor-2 mêle cinq formats d'image dont la prévalence va de 17 % à 62 %. À format égal,
l'AUROC monte un peu (RETFound 0,703, écart −0,036 [−0,056 ; −0,015] ; Green 0,791,
−0,044 [−0,066 ; −0,024] ; dépistage 0,783, −0,032 [−0,051 ; −0,012]) : une partie de
la baisse vient d'un décalage des scores d'un format à l'autre, mais l'essentiel reste
dans les formats eux-mêmes (Green de 0,68 en 2304×1536 jpg à 0,90 en 2240×1488 png).
Avec des prévalences si différentes, un recentrage par appareil effacerait du vrai
signal ; il n'est pas testé.

**DDR (12 nov.) : critère confirmé** (borne basse > 0 avec les deux regroupements ; *externe
exposé* pour Green, ne compte pas comme confirmation indépendante). Le schéma
d'EyePACS se reproduit : Green transfère bien mieux la tête RFMiD, mais, entraînés
dans la base, les deux modèles se valent ; les seuils RFMiD ne se transposent pas.
Conséquence prévue au plan : Green devient le meilleur candidat « modèle par défaut »
pour la rétinopathie diabétique, sous réserve de sa licence (non commerciale, voir
[droits](docs/DROITS_DONNEES.md)). Réserves : une seule cohorte, gradation par
lecteurs formés.

**À résolution égale sur DDR, l'avance de Green tient** (12 novembre, exploratoire, plan
fixé avant le calcul de Green en 224 px ; [script](scripts/ddr_resolution.py),
[résultats](results/ddr_resolution.json)). Green en 224 px : 0,758 [0,750 ; 0,767],
contre 0,654 pour RETFound, soit **+0,104 [+0,095 ; +0,113]** (+0,104 [+0,078 ; +0,131]
par heure de prise ; +0,108 à format égal). La résolution n'ajoute que +0,036
[+0,031 ; +0,040] (Green 392 − 224 px). Sur DDR, environ les trois quarts de l'avance
viennent donc du modèle, contrairement à EyePACS (+0,019 [−0,001 ; +0,038] à 224 px).
Scores RETFound recalculés identiques à ceux de la confirmation.

**Dépistage : la sensibilité se relève avec une tête apprise aussi sur EyePACS**
(12 novembre, après la décision du tuteur ; plan fixé avant calcul,
[script](scripts/dr_screening_sensitivity.py), [résultats](results/dr_screening_sensitivity.json)).
Tête Green « rétinopathie » apprise sur RFMiD et 80 % d'EyePACS (par patient), seuil
choisi sur les 20 % restants d'EyePACS pour 90 % de sensibilité, mesure unique sur DDR
(*externe exposé* pour Green ; mesures indépendantes : Messidor-2, DeepDRiD, FDR26) :

| DDR, toute rétinopathie | Seuil choisi sur | Sensibilité [IC 95 %] | Spécificité | VPP | AUROC |
|---|---|---|---|---|---|
| Tête RFMiD (actuelle) | validation RFMiD | 0,27 [0,26 ; 0,29] | 0,99 | 0,98 | 0,794 |
| **Tête RFMiD + EyePACS** | validation EyePACS | **0,87 [0,86 ; 0,88]** | 0,52 | 0,65 | 0,833 |
| Tête EyePACS seule (secondaire) | validation EyePACS | 0,90 [0,89 ; 0,91] | 0,48 | 0,63 | 0,860 |

**Critère atteint** (borne basse ≥ 0,80, aussi avec les groupes horaires). Sensibilité
« à adresser » (stade ≥ 2) 0,89 ; stade 1 : 0,64. AUROC +0,039 [+0,033 ; +0,045] par
rapport à la tête RFMiD. Le prix : environ une fausse alerte sur deux images sans rétinopathie,
acceptable en dépistage large (choix du tuteur), à réduire ensuite. Le seuil choisi sur
EyePACS se transpose à DDR (0,90 visé, 0,87 obtenu), contrairement à celui de RFMiD.
Réserve : la licence d'EyePACS limite son usage à la compétition (gardé en complément par
décision du tuteur).

**RETFound ne gagne pas à monter en résolution** (384 px, encodages de position
interpolés ; [résultats](results/green_analysis_retfound384.json),
[écart apparié](results/retfound_384_vs_224.json)) : EyePACS 0,651 contre 0,661 à
224 px (−0,010 [−0,020 ; −0,001]), APTOS 0,769 contre 0,827. Green à 392 px garde son
avance sur RETFound à 384 px : +0,075 [+0,053 ; +0,095] sur EyePACS, +0,068 à format
égal. Chaque modèle fait mieux à sa résolution d'origine : l'avantage de Green tient à
l'ensemble modèle et résolution, pas à la seule résolution.
Limites : le pré-entraînement de Green inclut ODIR, d'où l'absence de cette base.

**Choix du modèle** (décision du tuteur, 12 novembre) : **Green par défaut**, confirmé
sur DDR ; RETFound est gardé tant qu'il reste meilleur quelque part (DMLA, tête ODIR),
et sera retiré quand Green fera au moins aussi bien partout. Aux seuils de validation, les deux se valent en moyenne sur le test RFMiD
(F1 0,54 contre 0,50 ; [seuils Green](results/decision_rfmid_green.json)).

- **Très bien reconnues** (AUROC test > 0,94) : rétinopathie diabétique,
  DMLA, trous maculaires, myopie (RFMiD) ;
  cataracte et myopie (ODIR). Les classes à moins de 10 positifs ont un IC
  trop large pour conclure (signalées dans [`results/`](results/)) : par
  exemple RP, AUROC test 1,0 avec 2 positifs, est une preuve insuffisante,
  pas une performance parfaite.
- **AUROC ≠ décisions** : l'AUROC mesure le classement, indépendamment du
  seuil. Au seuil 0,5, le F1 macro n'est que de 0,26 sur RFMiD (0,48 sur
  ODIR) : les maladies rares dépassent rarement 0,5. Seuils par maladie,
  sensibilité/spécificité et calibration : voir
  [Décisions et calibration](#décisions-et-calibration).
- **Écart train/test de la tête** sur RFMiD (AUROC 0,98 contre 0,85) : un
  balayage d'une cinquantaine de réglages (régularisation, pondération des
  classes, standardisation, durée ;
  [script](scripts/sweep_head.py), [RFMiD](results/sweep_head_rfmid.json),
  [ODIR](results/sweep_head_odir.json)) n'apporte pas de gain démontré sur la
  validation : meilleurs écarts +0,003 (RFMiD) et +0,007 (ODIR), maxima de
  144 mesures, donc biaisés vers le haut. L'origine de la limite (features
  figées, classes très rares) reste une hypothèse.
- Sonde sur backbone figé, pas le fine-tuning complet des chiffres publiés
  par RETFound : attendre quelques points de moins. Le fine-tuning partiel
  (voir plus haut) gagne +0,026 en test.

**Références simples** (plan validé le 25 nov., passage unique,
[résultats](docs/plans/references_simples.md#résultat-passage-unique-du-25-novembre-2026)) :

| Comparaison (test, AUROC macro) | Écart [IC 95 %] | Lecture |
|---|---|---|
| Rétine, RFMiD : Green 0,871 − DINOv2-B généraliste 0,863 | +0,008 [−0,015 ; +0,035] | **Apport du modèle spécialisé non démontré** |
| Peau, ISIC 2019 : PanDerm 0,918 − profil seul (âge, sexe, site) 0,692 | +0,226 [+0,209 ; +0,240] | L'image apporte nettement plus que le profil |

Sur ce test, un modèle généraliste d'images naturelles fait à peu près aussi bien que Green ;
le choix de Green repose sur d'autres arguments (confirmations externes, dépistage, CPU).

<details>
<summary>Historique (prétraitement <code>none</code>, 2 et 3 novembre)</summary>

| Date | Données | Split | AUROC macro |
|---|---|---|---|
| 2026-11-03 | RFMiD, validation | officiel | 0,858 |
| 2026-11-03 | RFMiD, test (27 classes) | officiel | 0,832 |
| 2026-11-02 | ODIR, étiquettes patient | par patient 85/15 | 0,806 |
| 2026-11-03 | ODIR, étiquettes par œil | par patient 85/15 | 0,845 |

ODIR : le diagnostic patient recopié sur les deux yeux étiquetait faux
20,8 % des images ; le loader utilise l'étiquette de l'œil photographié
([explication](docs/guide/donnees.md#odir-5k)), d'où 0,806 → 0,845. Le passage au
split 70/15/15 (moins d'images d'entraînement) rend ces chiffres non
comparables aux résultats actuels.
</details>

## Explicabilité

Grad-CAM s'allume surtout sur le fond noir et les bords : il est trompeur
sur ce modèle (tokens « artefacts » des ViT MAE). L'explication de référence
est le **test d'occlusion**, qui cache des zones de l'image et mesure la
chute de la prédiction ([RFMiD](results/occlusion_rfmid_crop-mask.png),
[ODIR](results/occlusion_odir_crop-mask.png)).

Avec le redimensionnement direct ([avant](results/occlusion_odir.png)), la
DMLA d'ODIR prenait un **raccourci** : 92 % de l'effet d'occlusion tombait
hors de la rétine. ODIR mélange 87 formats d'image, dont certains très liés
à une maladie (60 % des 3456×3456 sont des glaucomes) : la forme de l'ovale
trahissait l'appareil. `crop-mask` donne la même géométrie à toutes les
images, et, sur les exemples examinés, l'effet revient sur la rétine :

| Classe | Effet hors rétine, `none` → `crop-mask` | Zones qui comptent (exemples examinés) |
|---|---|---|
| DMLA (A, ODIR) | 92 % → **5 %** | ✅ la région maculaire |
| DMLA (ARMD, RFMiD), RS | 34-39 % → 1-6 % | ✅ macula, lésions visibles |
| Myopie (MYA, M) | 15-37 % → 13-25 % | ✅ atrophie péripapillaire, effet diffus |
| Glaucome (G, ODIR) | 39 % → 32 % | 🟡 surtout le disque optique, en partie les bords |
| Cataracte (C) | — | ✅ le voile de toute l'image (aucune zone isolée ne compte) |

Hors rétine, toutes les images sont désormais noires et de même forme : ce
qui reste d'effet sur les bords ne peut plus trahir l'appareil par la
géométrie.

**Portée de ces mesures** : 3 images par classe, choisies parmi les positifs
les mieux prédits, avec un seul réglage d'occlusion (carré gris de 32 px).
Elles illustrent ; elles ne prouvent ni que le raccourci a disparu sur toute
la population (l'appareil peut aussi laisser des différences de couleur, de
netteté ou d'éclairage dans la rétine), ni que les zones utilisées sont les
lésions. À confirmer sur des cas tirés au hasard, erreurs comprises, avec
plusieurs réglages d'occlusion et la relecture d'un ophtalmologue. Contrôles
sur toute la population : voir [Robustesse](#robustesse).

**Occlusion sur un échantillon aléatoire stratifié** (ODIR, validation : 15
malades et 15 sains tirés au hasard par classe, erreurs comprises, mêmes
images pour les deux têtes ; IC de la différence appariée par bootstrap sur
les patients, les deux yeux et une image comptée dans plusieurs classes
étant tirés ensemble ;
[`scripts/occlusion_population.py`](scripts/occlusion_population.py),
[résultats](results/occlusion_population_odir.json)). Médiane sur les malades :

| Classe | Effet hors rétine `none` → `crop-mask` | Différence appariée [IC 95 %] | Fond gris (logit) `none` → `crop-mask` |
|---|---|---|---|
| DMLA (A) | 77 % → **12 %** | **−65 % [−77 ; −45]** | −5,8 → +0,4 |
| Glaucome (G) | 81 % → 48 % | −15 % [−37 ; −13] | −5,8 → −2,5 |
| Hypertension (H) | 61 % → 26 % | −29 % [−48 ; −22] | −6,2 → −2,9 |
| Myopie (M) | 37 % → 12 % | −25 % [−46 ; −17] | −5,3 → +1,6 |
| Toutes classes | 48 % → 20 % | −16 % [−24 ; −13] | −3,5 → −0,2 |

- Sans prétraitement commun, le raccourci par le fond était **réel sur la
  population**, et pas seulement pour la DMLA : glaucome, hypertension et
  myopie aussi.
- Avec `crop-mask`, la DMLA s'appuie sur la rétine (12 % hors champ pour 28 %
  de surface, fond gris sans effet).
- L'effet hors champ qui reste avec `crop-mask` (glaucome, rétinopathie
  diabétique, « autres ») ne peut pas être un raccourci d'appareil : ce fond
  est noir et **identique pour toutes les images**, il ne porte aucune
  information. C'est la réaction du modèle à la perturbation elle-même (un
  carré gris posé sur du noir) : pour ces classes, les cartes d'occlusion
  sont à lire avec prudence. La signature d'appareil qui subsiste dans la
  rétine (contrôle 1 de [Robustesse](#robustesse)) n'est pas mesurée par
  l'occlusion.

Méthode :
[GUIDE](docs/guide/prediction.md#contrôle-par-occlusion),
[prétraitement](docs/guide/entrainement.md#prétraitement-commun-crop-mask).

## Localisation des lésions

Les modèles regardent-ils les lésions ? Mesure contre les masques d'experts
d'IDRiD (81 images avec rétinopathie, découpage officiel 54/27 ; plan fixé avant
les résultats ; [analyse](scripts/localization_analysis.py),
[résultats](results/localization_idrid.json),
[exemples tirés au hasard](results/localization_examples.png)).

**Occlusion**, tête RFMiD jamais entraînée sur IDRiD. AUROC au pixel de la carte
contre les masques, et écart à la carte moyenne des autres images, qui capture
la seule position :

| 81 images | RETFound | Écart à la position | Green | Écart à la position | Green − RETFound |
|---|---|---|---|---|---|
| **Lésions** | 0,598 | +0,016 [−0,004 ; +0,039] | **0,657** | **+0,083 [+0,055 ; +0,110]** | **+0,059 [+0,030 ; +0,091]** |
| Exsudats durs | 0,664 | −0,021 [−0,051 ; +0,010] | 0,755 | +0,057 [+0,028 ; +0,090] | +0,091 [+0,058 ; +0,128] |
| Hémorragies | 0,528 | +0,028 [+0,004 ; +0,055] | 0,591 | +0,111 [+0,082 ; +0,141] | +0,063 [+0,020 ; +0,108] |
| Microanévrismes | 0,551 | −0,031 [−0,051 ; −0,014] | 0,620 | +0,054 [+0,036 ; +0,074] | +0,069 [+0,043 ; +0,095] |
| Disque optique (contrôle) | 0,756 | +0,037 [−0,014 ; +0,084] | 0,342 | −0,251 [−0,302 ; −0,198] | −0,414 [−0,484 ; −0,341] |

Les cartes de Green suivent les lésions au-delà de leur position typique et
évitent le disque optique. Celles de RETFound ne font pas mieux que la position
pour les lésions, et recouvrent davantage le disque (densité ×4,7 dans exactement 5 %
des pixels, ceux de plus fort score, contre ×0,25 pour Green ; même sens à 2 % et 10 %). L'accord reste modeste
(AUROC 0,66) : l'occlusion cache des carrés d'environ 1/7 de l'image.

**Segmentation** : régression logistique par case sur les tokens de patch,
54 images d'entraînement, 27 de test lues une fois. Précision moyenne (AP) sur
une grille de 56×56 ; la référence ne connaît que la position :

| Test (27 images) | Position seule | RETFound | Green | Green − RETFound | Green à la grille de RETFound (exploratoire) |
|---|---|---|---|---|---|
| Disque optique | 0,219 | 0,597 | **0,919** | +0,322 [+0,272 ; +0,374] | 0,748 |
| Exsudats durs | 0,140 | 0,425 | **0,651** | +0,226 [+0,204 ; +0,249] | 0,541 |
| Hémorragies | 0,047 | 0,243 | 0,309 | +0,066 [−0,001 ; +0,155] | 0,232 |
| Exsudats mous | 0,006 | 0,203 | 0,273 | +0,070 [−0,072 ; +0,282] | 0,262 |
| Microanévrismes | 0,030 | 0,037 | 0,083 | +0,046 [+0,031 ; +0,061] | 0,064 |

Les deux modèles dépassent nettement la position, sauf RETFound sur les
microanévrismes (+0,007). Une partie de l'avantage de Green vient de sa grille
plus fine : à grille égale, il garde l'avantage sur le disque, les exsudats durs
et les microanévrismes, pas sur les hémorragies. L'entrée reste en 392 px contre
224, donc modèle et résolution restent confondus.

Limites : 81 images d'un seul centre, toutes malades et choisies pour leurs
lésions ; une case compte comme positive dès un pixel de lésion, ce qui gonfle les
petites lésions ; la référence « autres images » reste estimée sur le même ensemble ;
une AP par case ne se compare pas aux scores au pixel du
challenge IDRiD. Pas de segmentation dans `predict.py`.

**Validation externe (DDR, 2 décembre 2026)** : la même segmentation, apprise sur
IDRiD et appliquée sans réapprentissage à 757 images de DDR (Chine, second centre),
reste nettement au-dessus de la position pour les exsudats durs : Green AP 0,447
contre 0,027, écart +0,421 [+0,396 ; +0,444], critère fixé avant calcul atteint
([plan et résultat](docs/plans/localisation_externe.md),
[rapport](results/localisation_externe.json)). RETFound, dont le pré-entraînement ne
contient pas DDR, dépasse aussi la position (+0,136) ; DDR fait partie du
pré-entraînement de Green. Hémorragies : Green 0,269 ; exsudats mous et
microanévrismes faibles (≈ 0,06). Cette validation porte sur la segmentation par
case, pas sur les cartes d'occlusion de `--explain`.

**Cartes de `--explain` sur DDR** (4 décembre, passage unique, plan validé par le tuteur
avant calcul, [plan et résultat](docs/plans/occlusion_externe.md),
[rapport](results/occlusion_externe.json)) : mêmes cartes que `predict.py --explain`
(Green, tête RFMiD servie), 757 images. Contre l'union des lésions, AUROC au pixel 0,673
[0,662 ; 0,685], écart à la position +0,123 [+0,111 ; +0,136], critère atteint ; les 5 %
de pixels les plus marqués contiennent 4,3 fois plus de lésions que le hasard. RETFound :
+0,016 seulement. DDR étant dans le pré-entraînement de Green, la mesure n'est pas aveugle ;
IDRiD reste la seule mesure aveugle. Les cartes restent une aide visuelle, pas une
segmentation.

**Seconde planche de `--explain`** (4 décembre, passage unique, plan validé par le tuteur
avant calcul, [plan et résultat](docs/plans/cartes_explain.md),
[rapport](results/cartes_explain.json)) : segmentation par case sur les tokens de Green,
apprise sur les 54 images d'apprentissage d'IDRiD, comparée à l'occlusion sur les mêmes
images. AUROC au pixel (union des lésions) 0,859 contre 0,657 sur IDRiD test (27 images,
aveugle), écart apparié +0,203 [+0,171 ; +0,236] ; 0,855 contre 0,673 sur DDR (757 images,
non aveugle), +0,182 [+0,171 ; +0,192]. Critère atteint ; mieux pour chaque lésion, le
moins pour les microanévrismes (+0,08 sur IDRiD test). La planche montre où sont
probablement les lésions, pas ce qui fait monter le score. Sur TJDR (hôpital Tongji,
104 images, base aveugle d'un autre centre, critère secondaire) : 0,835 contre 0,741, écart
+0,093 [+0,044 ; +0,138], critère atteint ; microanévrismes non tranchés.

## Décisions et calibration

L'AUROC mesure le classement ; un outil de dépistage décide oui/non. Seuils
par maladie **choisis sur la validation**, appliqués une fois au test
([`scripts/decision_metrics.py`](scripts/decision_metrics.py),
[RFMiD](results/decision_rfmid.json), [ODIR](results/decision_odir.json)).
Moyennes sur les maladies à au moins 10 positifs en validation et en test
(RFMiD : 14 sur 28, les 14 autres sont en **preuve insuffisante** ; ODIR :
8 sur 8) :

| Test | Seuil | Sensibilité | Spécificité | VPP | F1 |
|---|---|---|---|---|---|
| RFMiD | 0,5 fixe | 0,37 | 0,99 | 0,78 | 0,44 |
| RFMiD | F1 maximal (val) | 0,52 | 0,97 | 0,57 | 0,50 |
| RFMiD | dépistage : sensibilité ≥ 0,90 (val) | 0,82 | 0,76 | 0,29 | 0,37 |
| ODIR | 0,5 fixe | 0,44 | 0,94 | 0,61 | 0,48 |
| ODIR | F1 maximal (val) | 0,62 | 0,87 | 0,50 | 0,53 |
| ODIR | dépistage : sensibilité ≥ 0,90 (val) | 0,90 | 0,60 | 0,35 | 0,44 |

- Le seuil de 0,5 rate la majorité des malades : les seuils par maladie
  sont indispensables.
- En dépistage, la sensibilité visée sur la validation se retrouve sur le
  test d'ODIR (0,90) mais pas tout à fait sur RFMiD (0,82), et le prix est
  élevé en fausses alertes. Maladies utilisables en dépistage (sensibilité
  et spécificité ≥ 0,85 au test) : myopie (ODIR ; RFMiD juste en dessous,
  0,84 et 0,99), trou maculaire, rétinopathie diabétique et DMLA (RFMiD) ;
  la cataracte d'ODIR a une spécificité de 0,98 mais une sensibilité de
  0,70. Inutilisables en l'état : hypertension
  (ODIR, AP 0,08), drusen (DN), « autres » (O), excavation et pâleur
  papillaires (ODC, ODP), avec des centaines de fausses alertes.
- **Calibration** : les probabilités sont déjà bien calibrées (ECE 0,023
  sur RFMiD, 0,027 sur ODIR ; température ajustée sur la validation 1,09 et
  1,04, sans gain) : pas de calibrateur à ajouter.
- Le compromis sensibilité/fausses alertes de chaque maladie est une
  décision médicale : à fixer avec un ophtalmologue, sur la validation.

## Robustesse

Trois contrôles sur CPU, à partir des embeddings et des prédictions
sauvegardés, sans aucun réglage choisi
([`scripts/robustness_checks.py`](scripts/robustness_checks.py),
[résultats](results/robustness_checks.json)). L'appareil photo est repéré
par le format d'image d'origine.

**1. L'appareil reste lisible dans les embeddings, même avec `crop-mask`.**
Une régression logistique retrouve l'appareil à partir des embeddings
(exactitude équilibrée sur la validation) :

| | Appareils | Hasard | `none` | `crop-mask` |
|---|---|---|---|---|
| RFMiD | 3 | 0,33 | 1,00 | 1,00 |
| ODIR | 24 | 0,04 | 0,96 | 0,91 |

`crop-mask` supprime la signature géométrique, pas la signature de
l'appareil : elle passe par la rétine elle-même (couleur, netteté,
éclairage). Le prétraitement ne garantit donc pas, à lui seul, un modèle
indépendant de l'appareil.

**2. Pas d'usage de l'appareil détecté par ce contrôle, ce qui ne prouve pas
son absence.** AUROC
globale contre AUROC à appareil égal (paires malade/sain du même appareil,
`stratification_gap` dans [`metrics.py`](src/eval/metrics.py)). Un écart
positif signifierait qu'une partie du classement vient des différences de
prévalence entre appareils.

| Prédictions | Écart moyen | Classes à écart significatif (> 0) |
|---|---|---|
| ODIR validation, `none` | +0,033 | N (+0,044), O (+0,072) |
| ODIR validation, `crop-mask` | +0,015 | O (+0,057) |
| ODIR test, `crop-mask` | +0,000 | aucune |
| RFMiD test, `crop-mask` | +0,017 | DR (+0,009) et des classes à 3-14 positifs |

Pour la DMLA d'ODIR, l'AUROC à appareil égal passe de 0,831 (`none`) à
0,862 (`crop-mask`) en validation, et vaut 0,851 en test (AUROC globale
0,875, écart non significatif). **Limite** : sur ODIR, les maladies sont
concentrées sur certains appareils et les formats sont nombreux, si bien
que seules 4 à 21 % des paires malade/sain sont comparables à appareil
égal : ce contrôle a peu de puissance, il ne détecterait qu'un effet
marqué.

**3. Hors de leur base, les résultats tiennent pour la myopie, en partie
pour la DMLA, mal pour la rétinopathie diabétique.** Tête entraînée sur une
base, évaluée sur le test de l'autre (autres patients, appareils et
annotateurs), comparée à la même tête entraînée dans la base cible :

| Évalué sur | Maladie | Entraîné sur la même base | Entraîné sur l'autre base |
|---|---|---|---|
| RFMiD test | Rétinopathie diabétique | 0,947 | **0,820** |
| RFMiD test | DMLA | 0,957 | 0,947 |
| RFMiD test | Myopie | 0,986 | 0,977 |
| ODIR test | Rétinopathie diabétique | 0,783 | **0,637** |
| ODIR test | DMLA | 0,871 | **0,785** |
| ODIR test | Myopie | 0,998 | 0,996 |

Les définitions ne sont pas identiques d'une base à l'autre (stades de
rétinopathie, myopie « pathologique » dans ODIR), ce qui explique une
partie des écarts. Les chiffres obtenus dans une même base surestiment donc
la performance attendue ailleurs, surtout pour la rétinopathie diabétique :
une validation externe reste nécessaire avant toute conclusion clinique.

**4. Remèdes testés : seul l'entraînement sur les deux bases aide.**
Comparés sur la validation, maladies communes
([`scripts/domain_remedies.py`](scripts/domain_remedies.py),
[résultats](results/domain_remedies.json)) :

| Remède | Appareil lisible (RFMiD / ODIR) | AUROC macro dans la base | Effet |
|---|---|---|---|
| Aucun | 1,00 / 0,91 | 0,864 / 0,861 | référence |
| Normaliser les embeddings par base | 1,00 / 0,91 | 0,859 / 0,863 (centrage) ; 0,823 / 0,853 (z-score) | transfert pas meilleur, myopie dégradée |
| Effacer l'appareil (LEACE) | **0,33 / 0,04** (hasard) | 0,848 / 0,832 | appareil illisible, mais la tâche se dégrade et le transfert reste mauvais |
| **Une tête entraînée sur les deux bases** | 1,00 / 0,91 | — | aussi bon que la tête de chaque base, sur les deux |

L'effacement montre que, dans ces données, l'information d'appareil est
mêlée à de l'information utile : l'enlever coûte plus qu'il ne rapporte,
et le classifieur ne s'en sert déjà pas de façon mesurable (contrôle 2).
Le remède retenu est la **tête multi-source**. Lu une fois sur le test,
contre la tête de chaque base (différence appariée) :

| Test | Rétinopathie diabétique | DMLA | Myopie | Macro |
|---|---|---|---|---|
| RFMiD | 0,925 (−0,022 [−0,041 ; −0,004]) | 0,971 (+0,014) | 0,988 (+0,001) | −0,002 [−0,012 ; +0,010] |
| ODIR | 0,788 (+0,005) | 0,890 (+0,019) | 0,999 (+0,001) | +0,008 [−0,001 ; +0,018] |

Un seul modèle couvre donc les deux bases sans perte moyenne, au prix d'une
petite baisse significative de la rétinopathie diabétique sur RFMiD, que les
définitions différentes des deux bases expliquent probablement. Cela ne
prouve pas la généralisation à une **troisième** source : voir le contrôle 5.

**5. Validation externe : la rétinopathie diabétique se généralise mal.**
APTOS 2019 (3 662 images, Aravind Eye Hospital : autres patients,
appareils et annotateurs), sans rôle dans le développement au moment de cette
mesure, mais qui a depuis servi à d'autres analyses ; rien n'y est réglé, les seuils viennent de la validation de la base
d'origine ([`scripts/external_validation.py`](scripts/external_validation.py),
[résultats](results/external_aptos.json), voir le
[GUIDE](docs/guide/validations.md#validation-externe-aptos-2019)) :

| Tête entraînée sur | Test de sa base | **APTOS, toute rétinopathie** | APTOS, à adresser (stade ≥ 2) | Sensibilité au seuil « dépistage » (visée 0,90) |
|---|---|---|---|---|
| RFMiD | 0,947 | **0,827** [0,814 ; 0,839] | 0,816 | 0,51 (spécificité 0,96) |
| ODIR | 0,787 | **0,526** [0,507 ; 0,545] | 0,602 | 0,76 (spécificité 0,25) |
| RFMiD + ODIR | — | **0,738** [0,722 ; 0,753] | 0,784 | 0,79 (spécificité 0,42) |

- Les chiffres obtenus dans une base **surestiment nettement** la
  performance globale ailleurs : −0,12 pour la tête RFMiD ; la tête ODIR
  est au niveau du hasard sur APTOS. Pour la tête RFMiD, la baisse est
  compatible avec un effet de format d'acquisition (contrôle 7) : à format
  égal, elle est de 0,919. **EyePACS ne le confirme pas** (ci-dessous) : à
  format égal, 0,680.
- **Seconde base externe, EyePACS : la baisse est bien plus forte.**
  2 500 patients tirés au hasard (5 000 images, 26 % de rétinopathie, aucun
  doublon), programme de dépistage américain où le format d'image est peu
  lié au diagnostic (20 à 38 % de malades dans les formats fréquents)
  ([résultats](results/external_eyepacs.json)) :

  | Tête entraînée sur | **EyePACS, toute rétinopathie** | À format égal | À adresser (stade ≥ 2) | Sensibilité au seuil « dépistage » (visée 0,90) |
  |---|---|---|---|---|
  | RFMiD | **0,661** [0,639 ; 0,683] | 0,680 | 0,690 | 0,02 (spécificité 1,00) |
  | ODIR | **0,684** [0,665 ; 0,706] | 0,699 | 0,705 | 0,80 (spécificité 0,44) |
  | RFMiD + ODIR | **0,675** [0,653 ; 0,698] | 0,698 | 0,697 | 0,48 (spécificité 0,77) |

  Le format n'explique presque rien (écart de −0,015 à −0,023), et le
  résultat d'APTOS ne se transpose pas. Les trois têtes se valent (IC qui se
  recouvrent). Les stades légers pèsent lourd : tête RFMiD 0,568 pour le
  stade 1 contre le stade 0, 0,836 pour le stade 4 ; EyePACS compte plus de
  stades légers qu'APTOS, ce qui rend les deux AUROC peu comparables.
  Réserve : d'après l'article de RETFound-Green (Supp. Table 1), le
  pré-entraînement de RETFound (MAE, sans étiquette) inclut Kaggle EyePACS.
  La tête et les étiquettes restent externes, mais le backbone a pu voir ces
  images : EyePACS n'est pas totalement indépendant, et ce biais irait plutôt
  dans le sens d'un chiffre optimiste.
  **Une tête linéaire entraînée dans EyePACS atteint 0,785** [0,767 ; 0,803]
  (5 plis, par patient), contre 0,995 dans APTOS : avec ces embeddings et cette
  sonde, la tâche reste difficile sur cette base, sans changement de base. Ce
  n'est pas un plafond de l'information. La cause (qualité d'image, annotation, limite des embeddings
  figés) n'est pas établie. Le 0,995 d'APTOS est, lui, gonflé par le lien
  format/diagnostic.
- **Les seuils ne se transposent pas** : le seuil réglé pour 90 % de
  sensibilité sur la validation RFMiD n'en donne que 51 % sur APTOS. Un
  déploiement demanderait de recalibrer les seuils sur des images du site.
- La tête multi-source (contrôle 4) fait **moins bien** que la tête RFMiD
  seule sur APTOS : ajouter ODIR, dont les étiquettes de rétinopathie se
  transposent mal, dégrade la généralisation. Le choix « multi-source »
  valait pour couvrir RFMiD et ODIR, pas pour une base nouvelle.
- Diagnostic : une tête entraînée **dans** APTOS (validation croisée)
  atteint 0,995 : les embeddings APTOS séparent bien les classes, donc la
  préparation des images n'est pas en cause et l'échec vient du changement
  de base. Mais ce 0,995 est probablement **gonflé** (ci-dessous).
- **APTOS a un biais d'acquisition** : regroupées sans étiquette, ses images
  forment des groupes presque purs (85 % des images dans un groupe à moins
  de 10 % ou plus de 90 % de malades ; lien groupes/diagnostic 0,367),
  contre 31 % et 0,059 pour RFMiD, 0 % et 0,015 pour ODIR. Malades et sains
  semblent photographiés dans des conditions différentes. Une tête
  **entraînée** sur APTOS peut s'en servir ; la tête RFMiD, qui ne l'a
  jamais vue, non : la mesure externe ci-dessus reste valable.

**6. Adaptation à un nouveau site : le gain apparent vient surtout du biais
d'APTOS.** APTOS coupé en deux moitiés stratifiées et **groupées** (les
doublons d'images restent du même côté) : la moitié « site » sert à
adapter, la moitié « rapport » à mesurer ; le seuil few-shot est choisi
hors échantillon (validation croisée interne groupée sur les N images)
([`scripts/site_adaptation.py`](scripts/site_adaptation.py),
[résultats](results/site_adaptation_aptos.json)) :

| Adaptation (tête RFMiD) | AUROC (rapport) | Sensibilité | Spécificité |
|---|---|---|---|
| Aucune (seuil de la validation RFMiD) | 0,821 | 0,49 | 0,96 |
| Sans étiquette : centrage par domaine | 0,765 | — | — |
| Sans étiquette : CORAL | 0,819 | — | — |
| Seuil recalibré avec 50 images étiquetées du site | 0,821 | 0,87 | 0,46 |
| Tête réentraînée avec 50 images étiquetées du site | 0,977 | 0,79 | 0,98 |
| Tête réentraînée avec 400 images étiquetées du site | 0,987 | 0,92 | 0,97 |

- Sans étiquette, rien n'aide. Recalibrer le seuil approche la sensibilité
  visée, mais avec plus de 50 % de fausses alertes.
- Réentraîner la tête avec quelques dizaines d'images du site fait bondir
  l'AUROC globale, **mais ce gain vient surtout du lien format/diagnostic
  d'APTOS** : à format égal, ces têtes ne font pas mieux que la tête RFMiD
  (contrôle 7). On ne peut pas en conclure que « 50 images suffisent ».
- Les écarts-types sur dix tirages ne couvrent que la variabilité du
  tirage des N images, pas celle de la moitié « rapport ».

**7. À format égal, la tête RFMiD classe mieux : résultat compatible avec un
effet de format d'acquisition, à confirmer.** La strate est le **format
d'image d'origine**, indicateur indirect des conditions d'acquisition, pas
un identifiant d'appareil validé ; une différence entre AUROC globale et à
format égal montre une dépendance aux strates sans en identifier la cause
(appareil, sévérité, sélection, population). Analyse exploratoire, sur la
moitié « rapport » d'APTOS, doublons d'images regroupés ([`notebooks/colab_aptos_formats.ipynb`](notebooks/colab_aptos_formats.ipynb),
[`scripts/aptos_device_check.py`](scripts/aptos_device_check.py),
[résultats](results/aptos_device_check.json)).

- **Dans APTOS, le format donne presque le diagnostic** : sur 17 formats,
  presque tous ont 0-7 % ou 95-100 % de malades (lien format/diagnostic
  0,336). Seules 4 % des paires malade/sain sont comparables à format égal,
  réparties sur trois formats : 1050×1050 (41 % des paires, AUROC de la
  tête RFMiD 0,912), 2588×1958 (40 %, 0,974) et 2416×1736 (17 %, 0,836).

| Tête (moitié « rapport » d'APTOS) | AUROC globale | AUROC à format égal | Écart [IC 95 %] |
|---|---|---|---|
| RFMiD, jamais vu APTOS | 0,821 | **0,919** | −0,098 [−0,126 ; −0,068] |
| RFMiD + 50 images du site | 0,979 | 0,906 | +0,073 [+0,051 ; +0,100] |
| RFMiD + 200 images du site | 0,984 | 0,912 | +0,072 [+0,051 ; +0,098] |
| Entraînée sur la moitié « site » | 0,994 | 0,951 | +0,043 [+0,028 ; +0,062] |

- Les têtes entraînées avec des images APTOS **profitent du lien
  format/diagnostic** (écart positif) : leur AUROC globale de 0,98-0,99
  est gonflée ; à format égal, elles ne font pas mieux que la tête RFMiD.
- La tête RFMiD classe mieux à format égal (0,919) que globalement (0,821) :
  une partie de la baisse globale est compatible avec un décalage de ses
  scores d'un format à l'autre. Cela ne prouve ni que la reconnaissance
  externe vaut celle de RFMiD (les paires comparées ne sont pas les mêmes,
  ni la population), ni que le format est seul en cause.
- Piste du recalibrage par format : peu de marge sur EyePACS, où l'écart à
  format égal n'est que de −0,019 (contrôle 5). Il n'y a pas été testé.

**8. Recalibrage par appareil, sans étiquette : pas de gain démontré.**
Testé sur le transfert entre RFMiD et ODIR, dont les appareils
photographient malades et sains : scores ou embeddings recentrés appareil
par appareil, avec les images train et validation de la base cible sans
leurs étiquettes ; choix sur la validation, mesure sur le test
([`scripts/device_recalibration.py`](scripts/device_recalibration.py),
[résultats](results/device_recalibration.json)).

| Transfert (test) | AUROC macro sans recalibrage | Avec la méthode choisie sur la validation | Différence appariée |
|---|---|---|---|
| ODIR → RFMiD | 0,915 | 0,915 (aucune retenue) | — |
| RFMiD → ODIR | 0,806 | 0,809 (centrage des scores) | +0,003 [−0,017 ; +0,022] |

- Entre RFMiD et ODIR, l'AUROC globale est déjà proche de l'AUROC à
  appareil égal : l'échec du transfert ne vient pas d'un décalage de scores
  par appareil. La rétinopathie diabétique d'ODIR n'est reconnue qu'à 0,60
  même à appareil égal : c'est la définition des étiquettes, ou la
  représentation, qui transfère mal.
- Le gain vu sur la validation RFMiD → ODIR (+0,037) ne se confirme pas sur
  le test.
- Sur APTOS, où le décalage par appareil existe (contrôle 7), ce remède ne
  peut pas être évalué : malades et sains n'y partagent presque aucun
  appareil. Il reste une hypothèse : Messidor-2 ne s'y prête pas non plus (prévalence de 17 à 62 % selon le format).

## État du socle

| Étape | État |
|---|---|
| 1. Contrôle qualité (flou, résolution) | 🟡 Seuil de flou calibré ([résultats](results/quality_calibration.json)) : détecte le flou franc, pas les autres défauts de qualité ; signale sans filtrer par défaut. Fond d'œil, depuis le 25 nov. : avertissement appris (`--quality-warning`, DeepDRiD), validé sur DDR : 67 % des images non gradables signalées, 17 % de fausses alertes ; n'avertit que. Peau : contrôle de flou propre, calibré sur ISIC 2019 (100 % du flou σ 4 repéré, 3,2 % de fausses alertes, [détails](docs/DERMATOLOGIE.md)) |
| 2. Identification de la modalité | 🟡 Routeur entraîné et évalué (9 nov.) : 998/1 000 images bien routées sur d'autres sources ; actif par défaut dans `predict.py` en avertissement, jamais bloquant (décision du tuteur, 12 nov. ; [détails](docs/MODALITE.md)) ; ne distingue pas photo de peau et dermoscopie (2 déc. : 87 à 99,6 % des photos envoyées à la dermoscopie, [résultat](docs/plans/routeur_photos_peau.md)), d'où la déclaration `--dermoscopie` exigée par `--skin` |
| 3. Prétraitement fond d'œil | ✅ `crop-mask` (recadrage + masque commun), normalisation ImageNet, 224×224 |
| 4. Classification multi-label | ✅ RFMiD et ODIR, AUROC mesurée |
| 5. Localisation des zones suspectes | 🟡 v1 validée, v2 servie avec réserves. Seconde carte de `predict.py --explain` (où sont probablement les lésions, 7 déc.) validée sur trois bases contre l'occlusion : TJDR, *externe indépendant*, AUROC au pixel 0,835 contre 0,741 ; IDRiD test, aveugle pour Green, 0,859 contre 0,657 ; DDR, *externe exposé*, 0,855 contre 0,673 ([plan et résultats](docs/plans/cartes_explain.md)). Réserves : microanévrismes non tranchés sur TJDR ; la carte montre où sont les lésions, pas ce qui fait monter le score. Sur images sans rétinopathie (Messidor-2, 9 déc., [résultat](docs/plans/carte_lesions_images_saines.md)) : la planche met toujours 5 % de l'image en cyan, et une image saine sur deux a au moins une case à probabilité ≥ 0,5 ; le score de la carte ne sépare pas assez images saines et rétinopathies modérées ou plus (AUROC 0,813 [0,784 ; 0,839], critère ≥ 0,80 non atteint). Elle localise sur une image déjà jugée malade, elle ne détecte pas. Depuis le 10 déc., la planche servie est une **v2** apprise aussi sur des rétines saines, avec un plancher d'affichage : détection sur DeepDRiD 0,894 [0,874 ; 0,912] ; localisation sur TJDR 0,821 contre 0,835, limite de non-régression manquée de 0,003, servie avec l'accord du tuteur ; avec cet affichage, 26 % des images saines de DeepDRiD ont encore une case colorée, contre 90 % des rétinopathies modérées ou plus ([plan et résultat](docs/plans/carte_lesions_v2.md)). Confirmée sur FDR26 (Maroc, 11 déc.) : détection 0,870 [0,854 ; 0,887], écart v2 − v1 +0,019 [+0,009 ; +0,028] ; mais elle ne distingue pas les stades légers et ne colore rien sur 31 % des rétinopathies modérées ou plus : une planche sans couleur ne veut pas dire œil sain ([résultat](docs/plans/carte_lesions_v1_v2_fdr26.md)). Première carte (occlusion) gardée ([détails](docs/plans/occlusion_externe.md)) |
| 6. Explicabilité | 🟡 Grad-CAM peu fiable sur ce ViT (chaleur sur le fond). L'occlusion montre ce qui fait bouger le score ; la seconde carte de `--explain` (7 déc., étape 5) localise mieux les lésions, mais ne dit pas pourquoi le score monte. Aucune des deux n'explique la décision. Voir [Explicabilité](#explicabilité) |
| 7. Score de confiance calibré | ✅ Seuils par maladie choisis sur la validation ; ECE ≈ 0,02-0,03 sur RFMiD et ODIR. 26 nov. (plan validé, [résultat](docs/plans/score_de_confiance.md#résultat-passage-unique-du-26-novembre-2026)) : zone « à revoir » utile pour le mélanome (`--skin --review-band`), pas pour la rétinopathie ; score de rétinopathie mal calibré hors site (ECE ≈ 0,11). Le compromis par maladie reste une décision médicale |
| 8. Prédiction sur image nouvelle | ✅ `predict.py` ; avec les vrais poids, mêmes probabilités que l'entraînement (écart ≤ 10⁻⁶ sur 20 images, [contrôle](results/predict_check_odir.json)) |

## Données

| Base | Usage |
|---|---|
| RFMiD | Entraînement et test : 28 pathologies |
| ODIR-5K | Entraînement et test : 8 classes, volume complémentaire |
| APTOS 2019 | Transfert de la rétinopathie diabétique |
| EyePACS | Transfert de la rétinopathie diabétique (2 500 patients) |
| IDRiD | Localisation : 81 images avec masques d'experts ; gradation (516 images) : confirmation externe, 473 images après retrait de 43 images communes avec l'entraînement, résultats inchangés, même ville que RFMiD |
| Messidor-2 | Confirmation externe principale (1 744 images, 874 examens), base vue par aucun des deux modèles |
| DeepDRiD | Qualité d'image (notes d'experts) ; troisième confirmation externe (2 000 images, 500 patients), base vue par aucun des deux modèles |
| FDR26 | Quatrième confirmation externe (Maroc, 2 999 images, 1 918 patients), *externe indépendant* : Green − RETFound +0,073 [+0,046 ; +0,101] ; dépistage, sensibilité 0,621, seuil non transposé ([plan et résultat](docs/plans/fdr26.md)) |
| Jichi | Cinquième base externe du dépistage (Japon, 5 384 photos, 2 740 patients diabétiques), *externe indépendant* : sensibilité 0,758 au seuil servi, critère non atteint ([plan et résultat](docs/plans/jichi.md)) |
| DDR | Rétinopathie diabétique (12 522 images) et réglage `--dr-screening` : *externe exposé* pour Green (dans son pré-entraînement), ne compte pas comme confirmation indépendante ; localisation (757 images avec masques) |
| TJDR | Localisation : seconde planche de `--explain` (113 images de test, Tongji, Shanghai), *externe indépendant* |
| ISIC 2019 | Dermatologie, seconde indication : tête peau servie depuis le 20 nov. (PanDerm P, `predict.py --skin` ; DINOv2-B avant), seuils et contrôle qualité ; PanDerm − DINOv2-L, AUROC macro +0,037 [+0,030 ; +0,043] sur le test ([résultats](docs/DERMATOLOGIE.md#résultats)) |
| ISIC 2020 | Validation externe de la tête peau : AUROC mélanome 0,788 [0,765 ; 0,808] (DINOv2-B), 0,811 [0,788 ; 0,829] (PanDerm), critère (≥ 0,80) non atteint |
| MILK10k | Confirmation externe : PanDerm − tête DINOv2-B, mélanome +0,044 [+0,029 ; +0,058] |
| DERM12345 | Validation externe de la tête servie P : AUROC mélanome 0,947 [0,930 ; 0,962], critère J90 atteint |
| PAD-UFES-20 | Photos de smartphone : la tête peau ne s'y transpose pas, ni DINOv2-B (AUROC macro −0,21) ni PanDerm (AUROC cancer 0,594 contre 0,924 en place, critère non atteint) |
| DDI | Photos cliniques par phototype : AUROC malin contre bénin 0,570 en V-VI contre 0,543 en I-II, sans écart démontré (+0,028 [−0,110 ; +0,162]) ; images non versionnées |
| AI-Hub | Dépistage TSA depuis la rétine : piste fermée pour l'instant (30 nov., les auteurs de Yonsei indiquent que les données ne peuvent pas sortir de Corée) |

Arbitrage des cas d'usage : [docs/USE_CASES.md](docs/USE_CASES.md).

## Structure

```
run_baseline.py         entraînement d'une tête : contrôle qualité -> RETFound -> tête -> AUROC
predict.py              prédiction sur une image nouvelle (RETFound, RETFound-Green ; peau : PanDerm)
src/pipeline/           contrôle qualité, identification de modalité, inférence
src/data/               RFMiD, ODIR, APTOS, EyePACS, IDRiD, prétraitement crop-mask
src/models/             RETFound, RETFound-Green, fine-tuning, tête, cache d'embeddings
src/explainability/     occlusion, localisation, Grad-CAM
src/eval/               métriques, décisions, doublons, provenance des runs
scripts/                validations externes, analyses, poids, données
notebooks/              notebooks Google Colab et Kaggle (parties GPU)
tests/                  tests unitaires, bout-en-bout synthétique, données réelles
results/                résultats des runs, archivés
configs/                hyperparamètres de référence (non lus par les scripts)
docs/                   guide, carte du modèle, roadmap, cas d'usage
```

## Documentation

| Document | Contenu |
|---|---|
| [GUIDE.md](docs/GUIDE.md) | Installation, poids, données, exécution, validations externes, tests |
| [MODULARITE.md](docs/MODULARITE.md) | Registre des têtes servies, ajouter une tête ou une modalité |
| [DEFINITIONS_ETIQUETTES.md](docs/DEFINITIONS_ETIQUETTES.md) | Ce que chaque base appelle rétinopathie, non gradable ou mélanome |
| [plans/](docs/plans/) | Plans d'analyse proposés, fixés avant calcul |
| [MODEL_CARD.md](docs/MODEL_CARD.md) | Usage prévu, données, métriques, limites |
| [ROADMAP.md](docs/ROADMAP.md) | Jalons J30 / J60 / J90 |
| [USE_CASES.md](docs/USE_CASES.md) | Arbitrage entre fond d'œil, dermatologie et TSA |
| [CONFIANCE.md](docs/CONFIANCE.md) | Score de confiance : cas manqués et fausses alertes pour 1 000 images (yeux), par maladie et par sensibilité visée |
| [MODALITE.md](docs/MODALITE.md) | Routeur de modalité : fond d'œil, dermoscopie ou inconnu ; 998/1 000 images bien routées sur d'autres sources, un critère non atteint |
| [DERMATOLOGIE.md](docs/DERMATOLOGIE.md) | Seconde indication : plan fixé avant le run et résultats ISIC 2019 ; gain d'AUROC macro de PanDerm sur DINOv2-L de +0,037 [+0,030 ; +0,043] |
| [DROITS_DONNEES.md](docs/DROITS_DONNEES.md) | Licences des modèles et des données, points à trancher pour un usage en entreprise |
| [PARTNERS.md](docs/PARTNERS.md) | Fiche en anglais pour les partenaires de recherche : méthode, résultats, limites, ce qu'une collaboration demande |
| [PILOTE_PARTENAIRE.md](docs/PILOTE_PARTENAIRE.md) | Proposition de pilote, cibles partenaires, budget indicatif et critères de décision |
| [ADAPTATION_SITE.md](docs/ADAPTATION_SITE.md) | Adapter l'outil à un nouveau site : seuils à vérifier, données à fournir, temps de calcul mesurés |
| [CONTEXTE.md](docs/CONTEXTE.md) | Besoin, produits existants, cadre réglementaire et positionnement (sources datées) |
| [GLOSSAIRE.md](docs/GLOSSAIRE.md) | Termes médicaux et techniques expliqués aux non-spécialistes |
| [CHANGELOG.md](CHANGELOG.md) | Historique des versions |

## Licences et attributions

**Ce dépôt (© 2026 Marc Su) est sous licence [CC BY-NC 4.0](LICENSE)** (Attribution
- Pas d'Utilisation Commerciale) : réutilisation libre en citant la source, sans
usage commercial. C'est la licence de RETFound, dont deux fichiers du dépôt
sont adaptés : une licence plus permissive pour l'ensemble serait
incohérente.

⚠️ **RETFound est sous licence CC BY-NC 4.0** : recherche et usage non
commercial uniquement, pas dans un produit commercial sans licence des
auteurs. Détails et options : [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
RETFound-Green a sa propre licence de recherche non commerciale, plus restrictive,
et ses poids ne sont pas distribués ici. Pour citer ce travail :
[CITATION.cff](CITATION.cff).

Projet de recherche, pas un dispositif médical.
