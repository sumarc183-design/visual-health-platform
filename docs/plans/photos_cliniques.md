# Plan : photos cliniques et de smartphone, peau très foncée

**Statut : proposé le 30 novembre 2026, validé tel quel par le tuteur le 30 novembre 2026,
avant tout calcul.** Ce plan élargit l'évaluation de la tête peau au-delà de la dermoscopie.

## Pourquoi

- La tête peau servie (PanDerm « P ») n'est validée que sur la **dermoscopie**. L'ancienne
  tête DINOv2-B perdait 0,21 d'AUROC macro sur les photos de smartphone de PAD-UFES-20
  (12 novembre) ; **PanDerm n'y a jamais été mesurée**.
- La **peau très foncée n'est pas évaluée** : MILK10k a trop peu de teints 0 et 1 (environ 110
  lésions). C'est une limite d'usage écrite dans le README.

## Les bases retenues et écartées

| Base | Contenu | Utilité ici | Décision |
|---|---|---|---|
| **PAD-UFES-20** (sur le poste, CC BY 4.0) | 2 298 photos de smartphone, 1 373 patients ; BCC 845, ACK 730, NEV 244, SEK 235, SCC 192, **MEL 52** ; phototype renseigné pour 1 494 images (types 4 à 6 : 73) | photos de smartphone, cancers étiquetés | **retenue** (question 1) |
| **DDI**, Diverse Dermatology Images (Stanford AIMI) | 656 photos cliniques, 570 patients, diagnostics confirmés par biopsie ; Fitzpatrick I-II 208, III-IV 241, **V-VI 207** (48 malins) ([AIMI](https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images)) | seule base publique avec assez de peaux très foncées | **retenue** (question 2), accès à demander : accord d'usage recherche, non commercial ([DDI](https://ddi-dataset.github.io)) |
| SCIN (Google) | plus de 10 000 images, surtout des affections inflammatoires, allergiques et infectieuses ([Google Research](https://research.google/blog/scin-a-new-resource-for-representative-dermatology-images/)) | presque pas de cancers : ne mesure pas le mélanome | écartée (supprimée du poste le 30 nov., retéléchargeable) |
| Fitzpatrick17k | photos prises sur des sites web d'atlas | droits des images incertains | écartée |

**Biais à déclarer** : les auteurs de PanDerm ont évalué leur modèle sur PAD-UFES-20 (exemple
de leur code). PAD-UFES-20 ne figure pas dans les 11 sources de pré-entraînement listées, mais
la mesure n'est pas aveugle pour eux, comme pour HAM10000.

**Vérifié le 1er décembre 2026 dans l'article (arXiv:2410.15038, version 3, section
« Pretraining dataset for developing PanDerm »)** : ni DDI ni PAD-UFES-20 ne figurent parmi
les sources de pré-entraînement (cohortes MYM et HOP, MMT, ACEMID, NSSI, Edu1 et Edu2,
ISIC 2024, TCGA-SKCM, UAH89k). Les deux bases sont en revanche des **bases d'évaluation** des
auteurs : « DDI (2 classes) : We grouped the classes of the DDI dataset into melanoma and
others. The dataset contains 647 clinical images from the US. » Réserve : Edu1 et Edu2
(149 377 photos cliniques « curated from in-house educational resources ») ne sont pas
décrites image par image ; un recouvrement avec des photos publiques ne peut pas être exclu
à partir de l'article seul.

## Questions

1. **PanDerm sur photos de smartphone** (PAD-UFES-20). La tête P, apprise sur la dermoscopie
   d'ISIC 2019, appliquée telle quelle : AUROC « cancer » (BCC, SCC, MEL contre le reste) et
   AUROC macro sur les 6 classes, comparées à une tête linéaire apprise dans PAD-UFES-20
   (5 plis groupés par patient, comme le 12 novembre). Écart transfert − référence.
2. **Peau très foncée** (DDI, si l'accès est obtenu). AUROC « malin contre bénin » de la tête P
   dans chaque groupe de Fitzpatrick ; écart V-VI − I-II.

## Critères (fixés avant calcul)

- **Question 1** : PanDerm est jugée **transférable aux photos de smartphone** si la borne
  basse de l'IC à 95 % de l'écart transfert − référence (AUROC « cancer ») dépasse −0,05. Sinon,
  l'usage reste limité à la dermoscopie et la limite est réécrite avec le chiffre mesuré.
- **Question 2** : descriptive, sans critère de réussite (48 malins en V-VI : l'IC sera large).
  Un écart dont l'IC exclut 0 est écrit dans la limite d'usage ; sinon la limite devient
  « évaluée sur 207 images de peau très foncée, sans écart démontré », avec l'IC.
- IC par bootstrap sur les patients (1 000 tirages, graine 42) ; quasi-doublons regroupés
  avant tout découpage (cosinus ≥ 0,999 sur les représentations PanDerm).

## Conséquences prévues

- Rien n'est servi sans un second plan : si la question 1 réussit, une option « photo » de
  `predict.py` demanderait un seuil choisi sur une validation séparée.
- Aucune image ni étiquette de DDI n'est versionnée (accord d'usage) ; seuls les totaux par
  groupe sont publiés.

## Prérequis

- Validation du plan par le tuteur.
- Accès à DDI : demande de Marc sur le portail Stanford AIMI (compte et accord d'usage).
- Représentations PanDerm de PAD-UFES-20 : à extraire (environ 25 minutes sur le PC du projet,
  estimé à 0,6 s par image).

## Précisions de calcul (consignées le 30 novembre après l'audit)

L'audit du 30 novembre demande d'écrire dans le plan les choix de calcul qui changent l'AUROC.
Pour la question 1, ils étaient fixés dans `scripts/photos_cliniques.py`, commité (`c7ef8aa`)
avant la validation du plan (`c450a4e`) et avant le calcul (`1d0ab8e`) :

- correspondance des classes : ACK → AK, SEK → BKL, NEV → NV, BCC, SCC, MEL, comme le
  12 novembre ; DF et VASC absents de PAD-UFES-20, non évalués ;
- score binaire « cancer » (ou « malin » sur DDI) = somme des probabilités BCC + SCC + MEL de
  la tête, pour la tête P comme pour la référence ;
- référence : prédictions hors pli, 5 plis groupés par patient (graine 0), tête linéaire
  graine 42 ;
- écart : bootstrap apparié sur les mêmes tirages de patients (1 000 tirages, graine 42).

**Précision du 1er décembre (relecture du script)** : les IC des AUROC simples (par base, par
phototype, toutes images) ont été tirés avec la graine 0, valeur par défaut de `auroc_ci`, et
non 42 comme l'annonçaient les critères ; les écarts (apparié, V-VI − I-II) utilisent bien la
graine 42. Seul le tirage aléatoire de l'IC change, pas la méthode ni les points estimés ; les
résultats archivés ne sont pas recalculés (passage unique). Le script de la tête photo passe
la graine 42 explicitement.

**Question 2, substitution validée par le tuteur le 30 novembre, avant le calcul DDI** : DDI compte 656 images de
570 patients, mais ne fournit **aucun identifiant patient** (vérifié dans le chargeur officiel
des auteurs). Le bootstrap par patient annoncé est donc impossible. Substitution proposée : une
image = un groupe, fusionné avec ses quasi-doublons (cosinus ≥ 0,999) ; déclarée comme une
limite, car deux photos d'un même patient peuvent rester dans des tirages séparés et rendre
l'IC un peu trop étroit. Le CSV livré nomme la malignité `malignancy(malig=1)` (0/1) ; le
script accepte ce nom et la disposition des images dans un sous-dossier `images/`.

**Portée** : même en cas de succès, la question 1 n'aurait porté que sur le classement (AUROC)
dans cette cohorte ; le choix d'un seuil et sa validation sur un autre site restent des étapes
distinctes. Sur DDI, un IC qui recouvre zéro n'exclut pas un écart important.

## Résultat (passage unique du 30 novembre 2026)

**Question 1, photos de smartphone (PAD-UFES-20)** : calculé une seule fois le 30 novembre à
15 h 24, après la validation du plan (`scripts/photos_cliniques.py pad`,
`results/photos_cliniques_pad.json`). 2 298 photos, 1 373 patients ; 16 paires de
quasi-doublons fusionnées avec les patients avant le découpage.

| AUROC [IC 95 %] | Tête P, transfert | Tête apprise dans PAD-UFES-20 | Écart [IC 95 %] |
|---|---|---|---|
| « Cancer » (BCC, SCC, MEL contre le reste) | **0,594 [0,567 ; 0,622]** | 0,924 [0,912 ; 0,936] | **−0,330 [−0,357 ; −0,301]** |
| Macro, 6 classes (IC seuls) | [0,680 ; 0,720] | [0,909 ; 0,930] | −0,220 [−0,241 ; −0,201] |

- **Critère non atteint**, très nettement : la borne basse de l'écart (−0,357) est loin du
  seuil de −0,05. PanDerm ne se transpose pas aux photos de smartphone.
- Toutes les classes perdent : kératose actinique −0,41, mélanome −0,25 [−0,35 ; −0,18],
  carcinome basocellulaire −0,22.
- C'est plus bas que l'ancienne tête DINOv2-B sur la même base le 12 novembre (AUROC
  « cancer » 0,666) : sur les photos de smartphone, un modèle plus spécialisé en dermoscopie
  ne fait pas mieux.
- Réserve déclarée : les auteurs de PanDerm ont eux-mêmes évalué leur modèle sur
  PAD-UFES-20 ; le résultat va pourtant dans le sens d'un mauvais transfert.

**Conséquence, appliquée comme prévue** : l'usage reste limité à la dermoscopie ; la limite
d'usage du README, de la fiche modèle et de `docs/DERMATOLOGIE.md` donne maintenant le
chiffre mesuré. Aucune option « photo » n'est proposée.

**Question 2, peau très foncée (DDI)** : calculé une seule fois le 30 novembre au soir, après la
validation du plan et de la substitution (`scripts/photos_cliniques.py ddi`,
`results/photos_cliniques_ddi.json`, code `88248e7`). Base téléchargée par Marc sur Redivis
(Stanford AIMI) : 656 images, toutes présentes, CSV conforme au chargeur ; 2 paires de
quasi-doublons fusionnées. Tête P appliquée telle quelle, score « malin » = BCC + SCC + MEL.

| Phototype | Images | Malignes | AUROC malin contre bénin [IC 95 %] |
|---|---|---|---|
| I-II | 208 | 49 | 0,543 [0,458 ; 0,636] |
| III-IV | 241 | 74 | 0,612 [0,528 ; 0,685] |
| **V-VI** | **207** | **48** | **0,570 [0,471 ; 0,665]** |
| Toutes | 656 | 171 | 0,583 [0,532 ; 0,634] |

- **Écart V-VI − I-II : +0,028 [−0,110 ; +0,162]**. L'IC recouvre 0 : comme prévu, la limite
  devient « évaluée sur 207 images de peau très foncée, sans écart démontré », avec l'IC. Un IC
  aussi large n'exclut pas un écart important dans un sens ou dans l'autre.
- **Lecture indispensable** : DDI contient des photos cliniques, pas de la dermoscopie. Deux
  observations coexistent, sans que le protocole, descriptif, permette de relier l'une à
  l'autre : l'écart entre phototypes n'est pas démontré (IC large), et la tête classe à peine
  mieux que le hasard **dans tous les groupes**, comme sur les photos de smartphone
  (question 1). L'absence d'écart démontré ne veut donc pas dire que la tête fonctionne sur
  peau très foncée. Ce résultat ne dit rien de la dermoscopie sur peau très foncée, qui reste
  non évaluée.
- Limite de la substitution : sans identifiant patient, deux photos d'un même patient peuvent
  tomber dans des tirages séparés ; l'IC peut être un peu trop étroit.

**Conséquence, appliquée comme prévue** : la limite d'usage du README, de la fiche modèle et de
`docs/DERMATOLOGIE.md` donne les chiffres mesurés. Aucune image ni étiquette de DDI n'est
versionnée ; seuls les totaux par groupe sont publiés.
