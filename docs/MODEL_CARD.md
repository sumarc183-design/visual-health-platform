# Carte du modèle — Visual Health Platform (fond d'œil et dermoscopie)

Format inspiré des *Model Cards* (Mitchell et al., 2019).

## Description

Version candidate 1.7.0rc1 du 29 décembre 2026. K1 est le dépistage de la rétinopathie
servi par défaut (`--dr-screening`). La référence V reste disponible. Les deux modèles de fondation
rétiniens ci-dessous sont figés pour l’inférence.

| | RETFound (`RETFound_mae_natureCFP`) | RETFound-Green |
|---|---|---|
| Architecture | ViT-Large/16, 303 millions de paramètres | ViT-Small/14 à registres, 22 millions |
| Entrée, embedding | 224 px, 1 024 dimensions | 392 px, 384 dimensions |
| Pré-entraînement | Auto-supervisé (MAE), inclut Kaggle EyePACS | Auto-supervisé, inclut AIROGS (une partie), DDR et ODIR |
| Têtes disponibles | RFMiD, ODIR ; glaucome (`--glaucoma`, locale, non distribuée) | Dépistage précédent de la rétinopathie (par `--head`) ; RFMiD ; carte des zones suspectes |
| Lecture rapide | Référence du projet ; meilleur sur la DMLA de RFMiD | Meilleur classement externe de la rétinopathie |

**Dépistage de la rétinopathie (`--dr-screening`) avec K1, retenu le 29 décembre pour la
version de recherche ([décisions](REPONSE_DEMANDES_23_DEC.md#huit-décisions-du-29-décembre)).**

ConvNeXt-Tiny pré-entraîné sur ImageNet, tous ses poids réappris sur RFMiD + EyePACS (392 px,
`crop-mask`, [recette](plans/valeur_ajoutee.md)) ; servi comme les autres : corps figé hors dépôt
(`third_party/k1/`), dernière couche en tête suivie par Git, seuil lié à la tête. Au seuil fixé sur
EyePACS (0,0452) :

| Base | Unité | Sensibilité | Spécificité | Fausses alertes pour 100 |
|---|---|---:|---:|---:|
| MMRDR (Chine) | 11 118 images | 0,962 | 0,632 | 21,8 |
| Jichi (Japon), moitié « test » | 1 370 patients | 0,906 | 0,634 | 23,3 |
| SUSTech-SYSU (Chine), jamais lue | 1 219 images | 0,993 | 0,827 | 8,9 |
| Paraguay, jamais lue | 1 437 images | 0,977 | 0,561 | 21,7 |

**Toute rétinopathie par patient.** La [règle B](plans/k1_par_patient.md) est disponible dans
la version candidate. Les mesures sur DeepDRiD (sensibilité 0,985, spécificité 0,319,
443 patients signalés sur 500 dont 111 faux positifs) et Messidor-2 (0,931 et 0,412)
portent sur des bases déjà lues. L’interface exige deux yeux exploitables et suspend les
dossiers signalés. Ces restrictions supplémentaires doivent être évaluées sur site.
Le seuil patient reste indépendant du recalage par image.

**Grade ≥ 2 par image.** Le seuil effectif est le plus élevé du seuil image appliqué et du
seuil exploratoire de 0,12929. Le grade ≥ 2 par patient reste à évaluer. La carte Green
est un calcul distinct de celui de K1. V reste disponible par `--head`.

La peau passe par un troisième modèle figé, PanDerm-Large (`--skin`, voir
[Tête peau](#tête-peau-dermoscopie)).

- **Ce qui est entraîné** : une tête linéaire multi-label (une sortie par
  pathologie, sigmoïde) sur l'embedding. Les analyses externes réentraînent une
  tête à une seule sortie (rétinopathie) avec les mêmes réglages : ce n'est pas la
  tête multi-label servie.
- **Fine-tuning partiel** : expérience seulement, sur RETFound (4 derniers blocs) ;
  `predict.py` ne le charge pas.
- **Tâche** : classement multi-pathologies sur photo de fond d'œil, une image
  pouvant en porter plusieurs. Aucune tête n'est validée cliniquement.
- **Explicabilité** : test d'occlusion (zones dont le masquage fait chuter
  la prédiction). Grad-CAM est conservé pour comparaison mais trompeur sur
  RETFound (voir les limites).

## Usage prévu

- Recherche et évaluation du socle (contrôle qualité, embeddings, têtes par
  indication, explicabilité).
- Évaluation rétrospective sur les images déjà lues d'un centre partenaire : résultats
  agrégés seulement, sans score individuel transmis ni patient orienté
  ([pilote K1](PILOTE_K1.md)).
- Seuil recommandé : le seuil fixé d'avance de K1 (0,0452), réglé pour manquer le moins de cas
  possible, au prix de fausses alertes. Un seuil propre au site n'est pas recommandé.
- **Hors périmètre** : tout usage clinique, diagnostic ou aide à la décision
  médicale. Ce n'est pas un dispositif médical, il n'a été ni validé
  cliniquement ni évalué par un comité.
- **Composants tiers** : modèles et données de leurs auteurs, attributions dans
  [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Données d'évaluation

- **RFMiD** (challenge RIADD) : 28 pathologies retenues (au moins 5 positifs
  dans le train), splits train / validation / test officiels.
- **ODIR-5K** : 8 classes (Normal, Diabète, Glaucome, Cataracte, DMLA,
  Hypertension, Myopie pathologique, Autre), split 70/15/15 **groupé par
  patient** (premiers résultats : 85/15 sans test, validation identique). Étiquettes par œil reconstruites depuis les mots-clés
  diagnostiques (le diagnostic patient recopié sur les deux yeux étiquetait
  faux 20,8 % des images).

## Métriques

AUROC macro et par classe (référence du domaine, indépendante du seuil)
avec IC à 95 % par bootstrap (sur les patients pour ODIR, sur les images
pour RFMiD), F1 macro au seuil 0,5 (peu
parlant pour les classes rares ; seuils par maladie dans
`results/decision_*.json`), gap train − validation. Choix des variantes sur la
validation par différence appariée. « Lu une fois » vaut pour une expérience
donnée : les tests et bases externes ont depuis servi à plusieurs analyses, et ne
sont plus une confirmation indépendante d'une hypothèse formulée ensuite. Test
(`crop-mask`) : AUROC macro 0,846 sur RFMiD, 0,848 sur ODIR, et 0,871 sur RFMiD
avec Green. Résultats détaillés :
[RESULTATS](RESULTATS.md#résultats).

## Limites connues

- **Classes rares** : plusieurs pathologies RFMiD n'ont que quelques
  positifs en validation ou en test ; leur AUROC est instable (RP : 1,0 avec
  2 positifs en test, preuve insuffisante).
- **AUROC ≠ décisions** : au seuil 0,5, la plupart des malades sont ratés
  (sensibilité moyenne 0,37 sur RFMiD, 0,44 sur ODIR). Avec des seuils par
  maladie choisis sur la validation pour une sensibilité de 0,90, le test
  donne 0,82 (RFMiD) et 0,90 (ODIR), mais beaucoup de fausses alertes (VPP
  0,29 et 0,35). Probabilités bien calibrées sur RFMiD et ODIR (ECE ≈ 0,02-0,03) ;
  hors site, le score de rétinopathie de `--dr-screening` l'est mal (ECE 0,11 à 0,12 sur
  DeepDRiD et Messidor-2, [score de confiance](plans/score_de_confiance.md#résultat-passage-unique-du-26-novembre-2026)) :
  il ne se lit pas comme une probabilité sur un autre site. Plusieurs
  maladies restent inutilisables en dépistage (hypertension, drusen,
  « autres », anomalies papillaires) ; 14 classes RFMiD sur 28 ont trop peu
  de cas pour fixer un seuil. Le compromis par maladie reste à valider avec
  un ophtalmologue : le modèle ne fournit pas encore de décision de
  dépistage validée.
- **Statut du test ODIR** : hold-out constitué après les premières
  explorations, disjoint du train actuel par patient, mais tiré du train des
  runs antérieurs. Pas de validation externe.
- **Sonde sur backbone figé** : en dessous des chiffres publiés par RETFound,
  obtenus après fine-tuning complet. Un fine-tuning partiel (4 derniers
  blocs) gagne +0,026 en test RFMiD (0,873) ; sur APTOS, son gain global
  (0,974 contre 0,827) disparaît à format égal (−0,012, non significatif), et
  il ne fait pas mieux sur EyePACS (0,650 contre 0,661). RETFound-Green, servi
  par `predict.py` au choix, fait mieux en externe à 392 px (EyePACS 0,726, APTOS
  0,958, à tête égale), mais aucun gain n'est démontré à résolution égale (224 px :
  EyePACS 0,680, +0,019 [−0,001 ; +0,038]), et RETFound ne gagne pas à 384 px
  (EyePACS 0,651) : chaque modèle est meilleur à sa résolution d'origine, où Green
  reste devant. Il est moins bon sur la DMLA (−0,065).
  Le fine-tuning n'est pas servi.
- **Population et appareils** : jeux de données publics de quelques centres.
  Le format d'image, indicateur indirect de l'appareil, reste lisible dans les
  embeddings même avec `crop-mask`
  (exactitude équilibrée 1,00 sur RFMiD, 0,91 sur ODIR) ; pas d'usage
  détecté par le classifieur (AUROC à format égal), ce qui ne prouve pas son
  absence, et ce contrôle a
  peu de puissance sur ODIR. Entre bases, la performance baisse nettement
  pour la rétinopathie diabétique (0,947 → 0,820 sur RFMiD, 0,783 → 0,637
  sur ODIR) et pour la DMLA évaluée sur ODIR (0,871 → 0,785) : pas de
  validation externe, voir [RESULTATS](RESULTATS.md#robustesse). Effacer
  l'appareil des embeddings (LEACE) ou les normaliser par base n'y remédie
  pas ; une tête entraînée sur les deux bases fait aussi bien que la tête
  de chaque base, sur les deux (macro −0,002 et +0,008 en test), sauf la
  rétinopathie diabétique de RFMiD (−0,022, significatif).
- **Validation externe (APTOS 2019) : généralisation faible pour la
  rétinopathie diabétique.** AUROC 0,827 avec la tête RFMiD (0,947 sur son
  propre test), 0,526 avec la tête ODIR, 0,738 avec la tête multi-source.
  Les seuils réglés sur la validation ne se transposent pas (sensibilité
  0,51 au lieu de 0,90). Une tête entraînée dans APTOS atteint 0,995, chiffre gonflé par le lien
  entre format et diagnostic : cela ne montre pas à lui seul où le transfert
  échoue. Toute utilisation sur un nouveau site
  demande une évaluation et un recalibrage locaux. Réentraîner la tête
  avec quelques dizaines d'images du site donne 0,98 sur APTOS, mais ce
  chiffre est gonflé : dans APTOS, le format d'image d'origine (indicateur
  indirect de l'acquisition) donne presque le diagnostic, et ces têtes
  s'en servent (AUROC à format égal 0,906-0,951). La tête RFMiD classe
  mieux à format égal (0,919) que globalement (0,821) : résultat compatible
  avec un décalage de scores selon l'acquisition, à confirmer ; il ne
  prouve pas que la reconnaissance externe vaut celle de RFMiD. 6,8 %
  d'APTOS sont des doublons d'images, regroupés dans ces analyses.
- **Validation externe (EyePACS, 2 500 patients) : généralisation très
  faible.** AUROC 0,661 [0,639 ; 0,683] avec la tête RFMiD, 0,684 avec la
  tête ODIR, 0,675 avec la multi-source ; 0,680 à format égal pour la tête
  RFMiD, donc le 0,919 d'APTOS ne se transpose pas. Sensibilité 0,02 au seuil
  « dépistage » de la tête RFMiD (visée 0,90). Une tête entraînée dans
  EyePACS atteint 0,785 (performance de cette sonde linéaire, pas un plafond) :
  la tâche y reste difficile sans changement de base, cause non établie. Le pré-entraînement de RETFound inclut Kaggle
  EyePACS (sans étiquette, d'après l'article de RETFound-Green) : cette base
  n'est pas totalement indépendante du backbone. La tête RFMiD ne doit pas servir à dépister la
  rétinopathie diabétique, y compris avec ses seuils ; la tête de dépistage (`--dr-screening`,
  plus bas) est venue ensuite.
- **Confirmation (DDR, 12 522 images, Chine, 12 nov.) : même constat.** Tête RFMiD
  0,654 [0,644 ; 0,663] pour RETFound contre 0,794 [0,786 ; 0,802] pour RETFound-Green
  (+0,139 [+0,130 ; +0,149], critère fixé à l'avance confirmé) ; sensibilité au seuil
  « dépistage » 0,10 et 0,27. Entraînés dans DDR, les deux atteignent 0,938.
  **Correction du 13 nov. :** DDR fait partie du pré-entraînement de Green (pas de
  RETFound) ; cette confirmation est biaisée en faveur de Green et les mesures du
  dépistage sur DDR peuvent être optimistes. Confirmations faites depuis sur des bases
  vues par aucun des deux modèles : **IDRiD (13 nov.)** : Green
  0,933 contre RETFound 0,934, écart −0,001 [−0,017 ; +0,014] : pas d'avance de Green ;
  dépistage : sensibilité 0,957 [0,934 ; 0,976], spécificité 0,48. *Correction du
  16 décembre : base externe, 473 images après retrait de 43 images communes avec
  l'entraînement RFMiD ; même ville que RFMiD, avec un modèle d'appareil en commun.
  Sans ces images : sensibilité 0,952 [0,928 ; 0,975], spécificité 0,49,
  écart Green − RETFound +0,004 [−0,012 ; +0,021]
  ([détail](RESULTATS.md#idrid-doublons)).* **Messidor-2 (16 nov.,
  confirmation principale, 1 744 images, 874 examens)** : Green 0,747 contre RETFound
  0,667, écart +0,080 [+0,048 ; +0,111], confirmé ; dépistage : sensibilité 0,832
  [0,802 ; 0,859], spécificité 0,41, VPP 0,50 (critère ≥ 0,80 atteint de justesse).
  AUROC absolus bas : la tête RFMiD transfère mal les stades légers. **DeepDRiD (20 nov.,
  troisième base, 2 000 images, 500 patients)** : Green 0,886 contre RETFound 0,851,
  écart +0,035 [+0,017 ; +0,056], confirmé ; sur les seules images de qualité suffisante,
  +0,014 [−0,008 ; +0,039] ; dépistage : sensibilité 0,946 [0,928 ; 0,961], spécificité
  0,47. Green est confirmé sur trois bases sur quatre, les trois indépendantes (FDR26
  ajoutée le 7 décembre ; pas de gain démontré sur IDRiD).
- **Dépistage (12 nov.)** : une tête Green apprise sur RFMiD + EyePACS, seuil choisi sur
  une validation EyePACS, atteint une sensibilité de 0,87 [0,86 ; 0,88] sur DDR
  (spécificité 0,52), contre 0,27 avec la tête RFMiD. Au même seuil, sur FDR26 (Maroc, 7 déc.),
  la sensibilité tombe à 0,621 [0,598 ; 0,644], et sur Jichi (Japon, 17 déc.) à 0,758
  [0,735 ; 0,780], critère non atteint sur les deux : le seuil se vérifie sur chaque site
  ([FDR26](plans/fdr26.md), [Jichi](plans/jichi.md)). Servie par `predict.py --dr-screening`
  (`heads/dr_screening_green_head.pt`, `results/decision_dr_screening.json`).
  Réduire les fausses alertes en ajoutant RETFound (fusion ou moyenne des scores) ne
  marche pas : écart de spécificité sur DDR −0,008 [−0,020 ; +0,006] pour le candidat
  sélectionné en validation (13 nov., `results/dr_screening_specificity.json`). Une tête non
  linéaire sur les mêmes représentations ne marche pas non plus : gain moyen d'AUROC de +0,002
  sur cinq bases (22 déc., exploratoire, [plan et résultat](plans/tete_riche.md)).
- **Face à l'existant : pas de supériorité (Jichi, 20 déc., passage unique).** Un réseau
  classique (ConvNeXt-Tiny) réentraîné sur des données publiques classe mieux les patients :
  AUROC 0,906 [0,888 ; 0,924] contre 0,803 [0,777 ; 0,829], écart −0,103 [−0,127 ; −0,081] ;
  22,2 fausses alertes pour 100 examens à sensibilité 0,90, contre 37,9. Aucun écart démontré
  face à un modèle généraliste figé (DINOv2-B, 0,810). La spécificité reste loin de celle publiée
  par les systèmes autorisés (0,43 à 0,62 contre 0,85 à 0,91) ([modèle classique](plans/valeur_ajoutee.md),
  [systèmes autorisés](plans/comparaison_existant.md)).
- **RETFound-Green entièrement adapté (G, 23-24 décembre)** : mieux que V (étape 1 : +0,035 d'AUROC en moyenne sur cinq bases déjà lues), mais sur MMRDR, base jamais lue, les deux critères ne sont pas atteints : spécificité +0,095 au lieu de +0,10, et AUROC sous le modèle classique (0,906 contre 0,954). G n'est pas servi ([plan et résultats](plans/adaptation_green.md)).
- **K1 au seuil fixé sur EyePACS.** Par rapport à V, les fausses alertes diminuent sur
  [MMRDR, Jichi et SUSTech-SYSU](plans/k1_depistage.md). Au [Paraguay](plans/k1_paraguay.md)
  elles augmentent de 17,4 à 21,7 pour 100 images, avec une sensibilité de 0,977 contre 0,908.
  Sur les 719 images réservées après réglage sur 718 autres, le seuil local de K1 réduit
  les fausses alertes de 160 à 23 et augmente les omissions de 6 à 37 par rapport au seuil
  fixe de K1. [Analyse exploratoire appariée](../results/k1_paraguay_apparie.json) par image,
  sur une base déjà lue. La sensibilité passe de 0,983 à 0,898 : ce seuil local n'est donc pas
  recommandé, le seuil fixé d'avance reste celui qui manque le moins de cas.
- **Recalage hors site.** Le [guide](guide/prediction.md#probabilité-et-seuil-recalés-sur-un-site)
  décrit l’estimation puis l’activation après validation séparée. Le score n’exprime pas un
  risque individuel. Les mesures historiques d’erreur de calibration (ECE sous 0,05 sur
  DeepDRiD, IDRiD et Jichi, 0,075 sur Messidor-2) concernent V. K1 reste à valider sur site.
- **Localisation (IDRiD, 81 images) : les cartes d'occlusion ne prouvent pas que
  RETFound regarde les lésions** (0,598, +0,016 [−0,004 ; +0,039] par rapport à la
  seule position), et elles recouvrent davantage le disque optique. Green les suit
  mieux (0,657, +0,083 [+0,055 ; +0,110]) et évite le disque. L'accord reste
  modeste : ces cartes ne sont pas une preuve clinique et ne doivent pas guider une
  lecture.
- **Seconde carte de `--explain` (segmentation par case, 7 déc.)** : localise mieux les lésions
  que l'occlusion sur TJDR, IDRiD test et DDR, mais ne détecte pas : sur Messidor-2 (9 déc.),
  son score sépare images saines et rétinopathies modérées ou plus avec une AUROC de 0,813
  [0,784 ; 0,839] (critère ≥ 0,80 non atteint), aucune séparation pour les microanévrismes
  seuls, et une image saine sur deux a au moins une case à 0,5 ou plus. La planche met toujours
  5 % de l'image en cyan ([résultat](plans/carte_lesions_images_saines.md)). Servie depuis le
  10 déc. : la **v2**, apprise aussi sur 134 rétines saines, colore les cases au-dessus d'un
  plancher (0,4725) si la tête est positive. Détection sur DeepDRiD 0,894 [0,874 ; 0,912] ;
  localisation sur TJDR −0,014 [−0,023 ; −0,005] contre la v1, limite de −0,02 manquée de
  0,003, servie après accord. Sur DeepDRiD, avec l'affichage servi, 26 % des images
  saines ont au moins une case colorée, contre 90 % des rétinopathies modérées ou plus
  ([plan et résultat](plans/carte_lesions_v2.md)). **Confirmée sur FDR26 (Maroc, 11 déc.)** :
  détection 0,870 [0,854 ; 0,887], écart v2 − v1 +0,019 [+0,009 ; +0,028]. Mais elle ne distingue
  pas les stades légers (0,507) et, avec l'affichage servi, ne colore rien sur 31 % des
  rétinopathies modérées ou plus : **une planche sans couleur ne veut pas dire œil sain**
  ([plan et résultat](plans/carte_lesions_v1_v2_fdr26.md)).
- **Contrôle qualité** : seuil de flou calibré le 5 nov. (4,16 ; détecte
  79 à 90 % des images franchement floutées, signale ~2 % d'ODIR). Il ne
  détecte pas les images « mauvaise qualité » annotées dans ODIR (AUROC
  0,51 sur 21 images) : ce libellé n'est pas une annotation spécifique du flou. Le modèle n'est pas
  moins bon sur les images les moins nettes de RFMiD et ODIR. Il signale
  et ne retire rien par défaut (`predict.py --reject-unusable` pour
  refuser) : ce n'est pas un contrôle de qualité complet (exposition,
  champ, artefacts non mesurés).
  L'étude exploratoire du 9 novembre n'ajoute aucune détection en combinant
  luminance basse et flou aux seuils fixés ; seulement 2 patients « low image
  quality » en validation. Les 24 préannotations visuelles du train restent
  provisoires, sans validation clinique ([détails](QUALITE_EXPOSITION.md)).
- **Grad-CAM est trompeur sur ce modèle** : il s'allume sur le fond noir
  (artefacts des ViT MAE). L'explication de référence est l'occlusion
  (`scripts/occlusion_examples.py`), qui ne montre elle aussi que *où*, pas
  *pourquoi*.
- **Raccourci d'acquisition (réduit, pas exclu)** : sans prétraitement
  commun, 92 % de l'effet d'occlusion de la DMLA d'ODIR tombait hors de la
  rétine (format d'image lié à l'appareil). Avec `crop-mask`, par défaut, la
  part tombe à 5 % sur les exemples examinés (3 par classe, choisis parmi
  les mieux prédits) et l'AUROC s'améliore. Sur un échantillon tiré au
  hasard (15 malades par classe), la baisse est confirmée : 77 % → 12 %,
  différence appariée −65 % [−75 ; −50] ; sans prétraitement, le glaucome,
  l'hypertension et la myopie s'appuyaient aussi sur le fond. Cela ne prouve pas l'absence de
  biais d'appareil dans la population : des différences de couleur ou de
  netteté peuvent subsister dans la rétine. Le glaucome d'ODIR s'appuie
  encore en partie sur les bords (32 % de l'effet).
- **Écart train/test de la tête** sur RFMiD : AUROC 0,98 contre 0,85. Les
  réglages de tête essayés (balayage archivé, `results/sweep_head_*.json`)
  n'apportent pas de gain démontré.

## Tête peau (dermoscopie)

**Servie depuis le 20 novembre 2026 : PanDerm P**
(`heads/isic2019_panderm_head.pt`, `predict.py --skin`), PanDerm-Large figé et tête
linéaire à 8 classes apprise sur ISIC 2019, seuil « sensibilité » de la validation ISIC
2019. Usage : aide en dermoscopie, pas dépistage. Mélanome : AUROC 0,947 [0,930 ; 0,962]
sur DERM12345 (externe, critère fixé d'avance atteint), sensibilité 0,922 et spécificité 0,803 à ce
seuil ; sur le reste d'ISIC 2020 (dépistage), sensibilité 0,486.
Détails : [DERMATOLOGIE.md](DERMATOLOGIE.md#tête-peau-servie--panderm-p-20-novembre-2026).

Sous-groupes (26 novembre 2026, plan validé, [résultats](plans/sous_groupes_phototypes.md#résultat-passage-unique-du-26-novembre-2026)) :
Validée sur des images de dermoscopie seulement, pas sur des photos cliniques ou de smartphone. Depuis le 2 décembre 2026, `predict.py --skin` exige la déclaration `--dermoscopie` (image prise avec un dermatoscope) et refuse sinon : le routeur ne distingue pas une photo ordinaire d'une dermoscopie. Sur des photos de smartphone (PAD-UFES-20, 2 298 photos), la tête peau repère mal les cancers : AUROC 0,594 [0,567 ; 0,622], contre 0,924 pour une tête apprise sur ces photos ([résultat du 30 novembre](plans/photos_cliniques.md#résultat-passage-unique-du-30-novembre-2026)). Mélanome moins bien classé chez les patients de 40 ans ou moins : AUROC 0,764 contre 0,900 pour les autres patients sur MILK10k (52 mélanomes ; écart −0,136 [−0,221 ; −0,062]), 0,872 contre 0,916 sur ISIC 2019 (227 mélanomes ; −0,043 [−0,070 ; −0,017]). Sur peau plus foncée (classes 0 à 2 de `skin_tone_class`, une estimation fournie avec MILK10k, pas un phototype mesuré) : 0,793 contre 0,897 (137 mélanomes ; −0,103 [−0,149 ; −0,058]). Peau très foncée (DDI, photos cliniques, phototypes V-VI) : évaluée sur 207 images dont 48 malignes, sans écart démontré avec les phototypes I-II (AUROC malin contre bénin 0,570 [0,471 ; 0,665] contre 0,543 [0,458 ; 0,636] ; écart +0,028 [−0,110 ; +0,162], IC large). Sur ces photos cliniques, la tête classe à peine mieux que le hasard dans tous les groupes (0,583 [0,532 ; 0,634]) : la dermoscopie sur peau très foncée reste non évaluée ([résultat du 30 novembre](plans/photos_cliniques.md#résultat-passage-unique-du-30-novembre-2026)). Une tête apprise sur des photos de smartphone (PAD-UFES-20) ne se transpose pas non plus aux photos cliniques de DDI (AUROC 0,641 [0,593 ; 0,691], critère non atteint ; [résultat du 1er décembre](plans/tete_photo.md#résultat-passage-unique-du-1er-décembre-2026)). Zone « à revoir » (`--skin --review-band`, désactivée par défaut) : un score de
mélanome proche du seuil est signalé ; sur MILK10k, 6,4 % des lésions (336 sur 5 240, score à moins de 0,2524 du seuil en logit), et hors de cette zone
sensibilité 0,829 contre 0,802, spécificité 0,863 contre 0,843.

Tête servie jusqu'au 20 novembre, gardée en référence :
`heads/isic2019_dinov2b_head.pt` : DINOv2-B figé (même modèle que le routeur) et tête
linéaire à 8 classes, apprise sur ISIC 2019.
Détails et chiffres : [DERMATOLOGIE.md](DERMATOLOGIE.md).

| | Résultat |
|---|---|
| Test ISIC 2019 (même source) | AUROC macro 0,872 ; mélanome 0,874 |
| Seuils (validation ISIC 2019) | mélanome au test : sensibilité 0,75 / VPP 0,56 (F1), 0,94 / 0,32 (dépistage) |
| Contrôle qualité | flou au centre de l'image : 100 % du flou σ 4 repéré, 3,2 % de fausses alertes |
| **ISIC 2020 (externe)** | **mélanome 0,788 [0,765 ; 0,808]** : critère (≥ 0,80) non atteint ; pas dû au format 256 × 256 de la version Kaggle (contrôle : écart +0,000) |
| MILK10k (externe, 2025) | mélanome 0,842 [0,821 ; 0,862] ; une tête apprise aussi sur ISIC 2020 gagne +0,017 sur le mélanome mais perd sur le BCC et les nævus (non retenue ; PanDerm P servie depuis le 20 nov.) |
| PAD-UFES-20 (photos de smartphone) | AUROC macro −0,21 par rapport à une tête apprise sur place |

Limites : dermoscopie seulement (le routeur ne distingue pas photo et dermoscopie, le type
doit être déclaré) ; transfert insuffisant hors de la source d'apprentissage ; VPP très
basse à faible prévalence (0,03 au seuil dépistage sur ISIC 2020, 1,8 % de mélanomes).
Outil de recherche, pas de tri clinique.

## Tête glaucome (démonstration locale)

**Branchée sur le socle depuis le 7 décembre 2026** (`predict.py --glaucoma`) : RETFound figé
et tête linéaire apprise sur AIROGS (plan validé, passage unique du 27 novembre), seuil
« sensibilité 0,90 » choisi sur la validation AIROGS (0,0626). Elle n'est pas distribuée
(clause « pas de modification » d'AIROGS) : `scripts/save_glaucoma_head.py` la met au format
servi sur le poste qui la possède, sans réentraînement. Elle montre une modularité technique
(une nouvelle tête s'ajoute sans modifier le socle d'inférence), pas une généralisation externe
robuste, et ne sert pas à dépister le glaucome. Détails :
[plans/glaucome.md](plans/glaucome.md).

| Base | AUROC [IC 95 %] | Au seuil gelé | Statut |
|---|---|---|---|
| ODIR (principale) | **0,849 [0,818 ; 0,880]** | sensibilité 0,86, spécificité 0,64 | critère atteint |
| PAPILA (Espagne) | 0,828 [0,770 ; 0,886] | sensibilité 0,29, spécificité 0,99 | critère non atteint |
| HYGD (Israël, 8 déc.) | 0,764 [0,711 ; 0,813] | sensibilité 0,74, spécificité 0,66 | critère non atteint ([plan](plans/glaucome_hygd.md)) |
| Chákṣu (Inde, 8 déc.) | 0,650 [0,604 ; 0,694] | sensibilité 0,24, spécificité 0,89 | critère non atteint ([plan](plans/glaucome_v2.md)) |

Limites : le classement lui-même baisse d'un site à l'autre, pas seulement le seuil. Recaler
le seuil sur le site rend la sensibilité (0,87 sur PAPILA, 0,90 sur HYGD) au prix d'une
spécificité basse (0,44 et 0,36 ; [ADAPTATION_SITE.md](ADAPTATION_SITE.md)). Une tête v2
apprise sur quatre bases n'apporte aucun gain sur Chákṣu (+0,001 [−0,023 ; +0,026]) et n'est
pas retenue. Plus d'essai d'amélioration sur les bases déjà consultées : reprise seulement
avec un jeu de test indépendant jamais lu et un plan figé avant calcul.

## Considérations éthiques

Jeux de données publics dé-identifiés. Avant tout usage clinique :
validation clinique et évaluation des performances par
sous-groupe (âge, sexe, origine, appareil). Faite le 26 novembre 2026 pour l'âge, le sexe et
le teint de peau, là où les bases le permettent (peau : ISIC 2019, MILK10k ; rétine : ODIR) ;
la rétinopathie n'a pas pu être découpée (aucune base n'a l'âge ni le sexe), et l'origine
n'est pas disponible.
