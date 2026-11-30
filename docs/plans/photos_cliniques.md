# Plan : photos cliniques et de smartphone, peau très foncée

**Statut : proposé le 30 novembre 2026, à valider par le tuteur avant tout calcul.** Rien
n'est calculé. Ce plan élargirait l'usage de la tête peau au-delà de la dermoscopie : c'est
une décision du tuteur.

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
