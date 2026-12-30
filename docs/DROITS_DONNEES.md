# Droits sur les données et les modèles

Relevé du 8 novembre 2026, complété le 29 décembre 2026, demandé pour un projet d'entreprise. Ce n'est pas un avis
juridique : ce document recopie ce que disent les textes lus et liste ce qui reste à
trancher. Une licence peut changer : vérifier à nouveau avant toute diffusion.

## En bref

- **Accords commerciaux du 23 décembre 2026.** Le porteur du projet confirme l’accord
  des auteurs pour l’exploitation commerciale. Conserver en privé, pour chaque source,
  la réponse ou le contrat, le titulaire et le bénéficiaire, les versions couvertes,
  les droits sur les dérivés, l’hébergement et l’installation chez un tiers. Conserver
  les mentions d’attribution. Les licences d’origine restent documentées ci-dessous.
- **Diffusion à vérifier séparément.** L’exploitation du service et la redistribution des
  poids, images, étiquettes ou résultats individuels sont des opérations distinctes.
  Garder hors distribution les éléments dont le périmètre reste à confirmer, en particulier
  les dérivés ODIR et la tête glaucome apprise avec AIROGS.
- **Usage commercial a priori possible, en citant la source** : RFMiD, IDRiD (CC BY 4.0),
  ISIC SLICE-3D Permissive (CC BY).
- **Licence d'origine non commerciale** : RETFound (CC BY-NC 4.0), RETFound-Green (licence propre, qui
  exclut aussi les projets impliquant une entreprise sauf accord écrit), la plupart des
  jeux ISIC (CC BY-NC).
- **Règlement de compétition** : APTOS (recherche
  académique et enseignement), EyePACS (seulement pour la compétition et pendant sa durée,
  d'après le texte). Les deux interdisent de publier ou redistribuer les données.
- **Non vérifié** : ODIR (aucune licence trouvée).

## Modèles

| Modèle | Licence | Usage commercial ou en entreprise | Source |
|---|---|---|---|
| RETFound | CC BY-NC 4.0 | Accordé par les auteurs le 23 déc. 2026 | [dépôt](https://github.com/rmaphoh/RETFound_MAE), [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md) |
| RETFound-Green | Licence propre (CNCRL) | Accordé par l'auteur le 23 déc. 2026, en entreprise compris | [LICENSE](https://github.com/justinengelmann/RETFound_Green/blob/main/LICENSE) |
| DINOv2 (ViT-B/14, ViT-L/14) | Apache 2.0 | Possible avec attribution | [dépôt](https://github.com/facebookresearch/dinov2), [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md) |
| PanDerm-Large (tête peau servie par `--skin`) | CC BY-NC-ND 4.0, « non-commercial academic research purposes » | Accordé par les auteurs le 23 déc. 2026 ; pas de redistribution de poids modifiés | [dépôt](https://github.com/SiyuanYan1/PanDerm), [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md) |

## Jeux de données du fond d'œil

| Jeu | Usage dans le projet | Licence lue | Usage commercial | Source | À faire |
|---|---|---|---|---|---|
| RFMiD | Entraînement et test | CC BY 4.0 | Possible avec attribution (doi:10.21227/s3g7-st65) | [IEEE DataPort](https://ieee-dataport.org/open-access/retinal-fundus-multi-disease-image-dataset-rfmid) | Licence du miroir Kaggle utilisé non lue |
| IDRiD | Localisation | CC BY 4.0 (aussi dans le `LICENSE.txt` téléchargé) | Possible avec attribution (doi:10.21227/H25W98) | [IEEE DataPort](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid) | — |
| PAD-UFES-20 | Test de la tête peau et du routeur (photos de smartphone) | CC BY 4.0 (page Mendeley Data) | Possible avec attribution (doi:10.17632/zr7vgbcyr2.1) | [Mendeley Data](https://data.mendeley.com/datasets/zr7vgbcyr2/1) | — |
| DeepDRiD (photos classiques) | Contrôle qualité (notes d'experts), test du routeur (via RetinaMNIST), confirmation externe de la rétinopathie (20 nov., rien n'y est appris) | CC BY-SA 4.0 (fichier `LICENSE` du dépôt) | Possible avec attribution ; une œuvre adaptée doit être partagée sous la même licence (portée pour un modèle entraîné à faire vérifier) | [dépôt](https://github.com/deepdrdoc/DeepDRiD), doi:10.1016/j.patter.2022.100512 | — |
| ODIR-5K | Entraînement et test | Aucune trouvée | Inconnu ; données fournies par Shanggong Medical Technology | [site du challenge](https://odir2019.grand-challenge.org/) | Lire la page de téléchargement, ou écrire à ODIR@sgex.cn |
| APTOS 2019 | Validation externe | Règlement de compétition, section 7 | Accordé le 23 déc. 2026 ; pas de redistribution | [règlement](https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules) | Voir ci-dessous |
| EyePACS (Kaggle 2015) | Validation externe ; apprentissage de la tête de dépistage V (4 002 images, 998 en validation) ; apprentissage et validation de K1 sur Kaggle (17 déc.), K1 servi par `--dr-screening` depuis le 29 déc. ; représentations DINOv2-B calculées sur Kaggle, puis tête de K3 apprise sur le PC au moment du rapport. Scores et identifiants par image gardés hors dépôt | Règlement de compétition, section « Data » | Accordé le 23 déc. 2026 ; pas de redistribution | [règlement](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/rules) | Voir ci-dessous |
| AIROGS Lite, jeu de développement (Rotterdam EyePACS, de Vente et Sánchez, Université d'Amsterdam) | Plan glaucome du 27 nov. : apprentissage et validation seulement | CC BY-NC-ND 4.0 (page Zenodo, lue le 27 nov.) | Accordé par les auteurs le 23 déc. 2026 ; pas de diffusion d'une œuvre adaptée | [Zenodo](https://zenodo.org/records/7056954), doi:10.5281/zenodo.7056954 | Fichiers locaux identiques à ceux de Zenodo (md5 vérifiés le 27 nov.). Statut d'une tête apprise au regard de la clause ND à trancher ; d'ici là, la tête reste hors du dépôt |
| PAPILA (Hospital Reina Sofía, Murcie) | Plan glaucome du 27 nov. : confirmation secondaire, rien n'y est appris | CC BY 4.0 (champ « License » de la page figshare, lu par l'auteur le 27 nov. ; le README de l'archive n'en indique aucune) | Possible avec attribution ; les auteurs demandent de citer l'article, pas le dépôt | [figshare](https://doi.org/10.6084/m9.figshare.14798004.v1), doi:10.1038/s41597-022-01388-1 | Archive v1.1 téléchargée le 27 nov. (md5 7d73fc5157d44b221a62ed5a4baf3779), 488 images |
| HYGD (Hillel Yaffe Medical Center, Hadera) | Plan glaucome du 8 déc. : second site de confirmation, rien n'y est appris | ODC-By 1.0 (page PhysioNet et `LICENSE.txt`, lus le 8 déc.) | Possible avec attribution | [PhysioNet](https://doi.org/10.13026/m92s-0z95), version 1.1.0 | Accès libre, téléchargée le 8 déc. ; 747 images, empreintes SHA-256 vérifiées |
| Chákṣu IMAGE (Manipal et IISc, Inde) | Plan glaucome v2 du 8 déc. : test final, rien n'y est appris | CC BY 4.0 (métadonnées DataCite du DOI, lues le 8 déc. ; le champ licence de l'API figshare est vide) | Possible avec attribution | [figshare](https://doi.org/10.6084/m9.figshare.20123135), doi:10.1038/s41597-023-01943-4 | Accès libre ; seules les 1 345 photos d'origine et les décisions des experts ont été téléchargées le 8 déc. (1,5 Go sur 11), CRC des archives vérifiés |
| Jichi (Jichi Medical University, Japon) | Plans Jichi et valeur ajoutée du 17 déc. : base externe du dépistage | CC BY 4.0 (métadonnées DataCite du DOI, lues le 17 déc. ; la page figshare ne montre pas de licence) | Possible avec attribution | [figshare](https://doi.org/10.6084/m9.figshare.4879853.v1), doi:10.1371/journal.pone.0179790 | Accès libre ; 9 939 photos téléchargées le 17 déc., empreinte MD5 de l'archive vérifiée. Avant un usage commercial, faire confirmer la licence par les auteurs |
| FDR26 (Maroc) | Dépistage (7 déc.), adaptation du seuil, carte de lésions v1/v2 (11 déc.) : rien n'est appris par les modèles ; un seuil est recalé sur une moitié des patients | CC BY 4.0 et MIT (page Zenodo, v3) | Possible avec attribution | [Zenodo](https://doi.org/10.5281/zenodo.23101200) | Accès libre ; images et grades gardés en local. La fiche cite des personnes non diabétiques, les métadonnées du lot un diabète pour toutes les images : à éclaircir avant de décrire la population |
| TJDR (Chine, hôpital Tongji) | Test de localisation des cartes de lésions : rien n'y est appris | Apache 2.0 (licence du dépôt GitHub, vue le 11 déc. ; rien de distinct pour les images) | Possible a priori ; portée sur les images à confirmer | [dépôt](https://github.com/NekoPii/TJDR) | Images gardées en local |
| MMRDR (Chine, Tang et al., 2025) | Base jamais lue : G, V et K1 (23-24 déc.), calibration de K1 (29 déc.) ; rien n'y est appris | Aucune licence affichée (API figshare, lue le 29 déc.) | Accordé par les auteurs le 30 décembre 2026 | [figshare](https://doi.org/10.6084/m9.figshare.29423747.v2) | Téléchargée le 23 déc., MD5 de figshare vérifiés ; images et grades gardés en local |
| SUSTech-SYSU (Chine, Lin et al., 2020) | Base jamais lue : V et K1 (24 déc.), calibration de K1 (29 déc.) ; rien n'y est appris | Aucune licence affichée (API figshare, lue le 29 déc.) | Non établi : à demander aux auteurs | [figshare](https://doi.org/10.6084/m9.figshare.12570770.v1) | Téléchargée le 24 déc., MD5 vérifié ; images et grades gardés en local |
| Paraguay (Hôpital de Clínicas, Asunción ; Castillo Benítez et al., 2021) | Base jamais lue : V et K1 (24 déc.), seuil local de K1 (exploratoire), calibration de K1 (29 déc.) | CC BY 4.0 (page Zenodo) | Possible avec attribution (*Data in Brief* 36, 2021) | [Zenodo](https://zenodo.org/records/4891308) | Téléchargée le 24 déc., MD5 vérifié ; images gardées en local |

Les pages IEEE DataPort indiquent à la fois un accès ouvert aux utilisateurs connectés et
un abonnement requis : à vérifier sur la page de téléchargement.

**ODIR, vérification du 9 novembre 2026 :** l'accueil du challenge et les pages
[Download](https://odir2019.grand-challenge.org/Download/) et
[dataset](https://odir2019.grand-challenge.org/dataset/) ont renvoyé une erreur HTTP
403 lors de la consultation. Leurs conditions n'ont donc pas pu être lues ; la
licence reste non vérifiée. À faire : consulter ces pages depuis un navigateur
connecté, ou demander les conditions à ODIR@sgex.cn. Aucun message n'a été envoyé.

**ODIR, nouvelle vérification du 11 novembre 2026 (navigateur) :** l'accueil et la
page [dataset](https://odir2019.grand-challenge.org/dataset/) sont lisibles. Elles
décrivent le jeu (5 000 patients, données collectées par Shanggong Medical Technology,
publication « conforme aux règles éthiques et de confidentialité chinoises ») mais
**n'indiquent aucune licence ni condition d'usage**. La page
[Download](https://odir2019.grand-challenge.org/Download/) renvoie toujours
« Forbidden » : elle n'est accessible qu'aux participants inscrits au challenge
(bouton « Join »). Licence toujours non vérifiée. Pistes : s'inscrire au challenge
pour lire la page de téléchargement et ses conditions, ou écrire à ODIR@sgex.cn.
Aucune inscription ni aucun message n'a été fait.

### Règlements APTOS et EyePACS (lus le 8 novembre 2026)

**APTOS 2019**, section 7 A : « You may access and use the Competition Data for
non-commercial purposes only, including for participating in the Competition and on
Kaggle.com forums, and for academic research and education. » Section 7 B : « You agree not
to transmit, duplicate, publish, redistribute or otherwise provide or make available the
Competition Data to any party not participating in the Competition. »

**EyePACS** (California Healthcare Foundation, 2015) : « Participants must use the Data
solely for the purpose and duration of the Competition [...] and agree not to transmit,
duplicate, publish, redistribute or otherwise provide or make available the Data to any
party not participating in the Competition. » Et : « participation in the Competition shall
not be construed as having or being granted a license [...] in any of the Data. »

Conséquences relevées le 8 novembre (usage réglé le 23 décembre 2026 par l'accord des auteurs, voir
le tableau ; la redistribution reste exclue) :
- EyePACS : le texte ne prévoit aucun usage après la compétition, même de recherche. Notre
  validation externe sort a priori de ce cadre, comme l'apprentissage de la tête de dépistage
  servie et des modèles de comparaison K1 et K3 (ajouté le 18 décembre 2026).
- APTOS : recherche académique et enseignement seulement ; un projet d'entreprise n'est
  pas clairement couvert.
- Les deux : les étiquettes et les identifiants d'images font partie des données. Plusieurs
  fichiers de `results/` publiés en contiennent (stade par image).

**MedMNIST+** (routeur de modalité : radiographies, frottis, OCT, échographie, scanner,
RetinaMNIST) : CC BY 4.0 pour la collection ([Zenodo](https://zenodo.org/records/10519652)) ;
chaque jeu d'origine garde ses propres conditions, non relues une à une.

## Dermatologie (seconde indication, J60)

| Jeu ISIC | Images | Tâche | Licence | Patient identifié |
|---|---|---|---|---|
| 2018, tâche 3 (HAM10000) | 10 015 entraînement | 7 diagnostics | CC BY-NC | Non indiqué |
| 2019 | 25 331 entraînement | 8 diagnostics (9 au test) | CC BY-NC | Non (identifiant de lésion seulement) |
| 2020 (SIIM-ISIC) | 33 126 entraînement | Mélanome contre bénin | CC BY-NC | Oui |
| 2024 SLICE-3D | 401 059 entraînement | Cancer cutané confirmé, binaire | CC BY-NC | Oui |
| **2024 SLICE-3D Permissive** | 217 477 entraînement | Idem | **CC BY** | Oui |
| MILK10k (confirmation PanDerm) | 10 480 images | Diagnostics de lésions (dermoscopie et photo clinique) | Non relue : à lire sur la page du challenge avant toute diffusion | À vérifier |
| DERM12345 (validation externe de la tête servie) | 12 345 images, 1 627 patients | 8 diagnostics utilisés | CC BY (archive ISIC, collection 399, d'après le GUIDE) | Oui |
| DDI (Stanford AIMI, photos cliniques ; hors ISIC) | 656 images, 570 patients | Test externe seulement | Accord d'usage Stanford AIMI ; usage commercial accordé le 23 déc. 2026 ; aucune image ni étiquette publiée | Oui |

Source : [ISIC Challenge Datasets](https://challenge.isic-archive.com/data/) et
[conditions d'utilisation de l'archive](https://www.isic-archive.com/terms-conditions).
Ces conditions interdisent par ailleurs toute « utilisation commerciale du Site », sans
préciser si cela couvre les jeux de challenge téléchargés. Usage commercial des jeux ISIC
accordé le 23 décembre 2026.

SLICE-3D Permissive est le seul grand jeu ISIC compatible a priori avec un usage
commercial. Ce sont des recadrages de photos du corps entier, pas des images de
dermoscopie : la tâche et la qualité d'image diffèrent des autres jeux ISIC.

## Têtes publiées dans le dépôt (11 novembre 2026)

Les têtes `heads/*.pt` (couches linéaires et routeur, 0,5 Mo) sont suivies par Git
depuis le 11 novembre, à la demande de l'auteur, pour qu'un clone soit utilisable. Elles
sont entraînées sur RFMiD et ODIR (licence d'ODIR non vérifiée) au-dessus de RETFound,
RETFound-Green et DINOv2 ; usage commercial accordé le 23 décembre 2026, comme pour les
modèles de base.

Depuis le 20 novembre, `heads/isic2019_panderm_head.pt` (tête peau servie) est apprise sur
ISIC 2019 au-dessus de PanDerm-Large. Ce n'est pas une modification des poids PanDerm, qui
ne sont ni copiés ni redistribués ; mais elle n'a de sens qu'avec eux, sous CC BY-NC-ND.
Licence revérifiée le 1er décembre 2026 sur le dépôt des auteurs : code et poids sous
CC BY-NC-ND 4.0, « non-commercial academic research purposes » avec attribution ; aucune
clause sur les modèles appris au-dessus de PanDerm.

Lecture retenue (ce n'est pas un avis juridique) : la tête ne contient aucun paramètre de
PanDerm et n'en modifie aucun ; c'est un classifieur linéaire appris sur les sorties du
modèle, comme le « linear probing » que les auteurs proposent eux-mêmes. Elle n'est donc
pas traitée comme une version modifiée des poids. Elle hérite de leurs conditions, usage commercial
accordé le 23 décembre 2026 :

- attribution à PanDerm et à ISIC ;
- les poids PanDerm ne sont ni copiés ni redistribués : chaque utilisateur les télécharge
  chez les auteurs et accepte leur licence ;
- aucun poids de PanDerm affiné (fine-tuning) n'est produit ni publié par le projet.

**Confirmation écrite demandée aux auteurs** (brouillon préparé le 1er décembre, envoyé par
l'auteur) ; usage couvert par l'accord du 23 décembre 2026. Si les auteurs s'opposent à la publication de la tête, elle est retirée du dépôt et
gardée en local, comme la tête glaucome.

## Fichiers dérivés de DDR (20 novembre 2026)

`results/quality_ddr_review_sample.csv` (105 noms d'images DDR et une catégorie déduite
des étiquettes DDR et des scores du détecteur de qualité) est dérivé de DDR et relève donc
de sa licence, **CC BY-NC-SA 4.0** (attribution à Li et al., partage à l'identique), et non
de la licence du dépôt. Les résultats agrégés (`results/quality_ddr_*.json`) ne contiennent
aucune donnée par image. Les scores et étiquettes DDR par image restent en local.

## Cohorte de confirmation : candidates (11 novembre 2026)

**Le lot EyePACS prévu pour la confirmation n'est probablement pas utilisable** : son
règlement limite l'usage à la compétition et à sa durée (voir plus haut). Quatre bases
de rétinopathie diabétique jamais utilisées dans le projet peuvent le remplacer. Toutes
sont gradées selon l'échelle internationale (0 à 4). Usage commercial accordé le
23 décembre 2026 pour BRSET, DDR et Messidor-2.

| Base | Images | Licence lue | Accès | Remarques |
|---|---|---|---|---|
| [BRSET](https://physionet.org/content/brazilian-ophthalmological/1.0.2/) (Brésil, 2010-2020) | 16 266 (8 524 patients) | PhysioNet Credentialed Health Data License 1.5.0 ; usage commercial accordé le 23 déc. 2026 | Compte PhysioNet accrédité, formation CITI, accord signé | Population nouvelle ; aussi d'autres pathologies (multi-label) ; identifiants patients |
| [DDR](https://github.com/nkicsl/DDR-dataset) (Chine) | 13 673 (9 598 patients, d'après l'article) | CC BY-NC-SA 4.0 (README) ; usage commercial accordé le 23 déc. 2026 ; partage à l'identique | Téléchargement libre (Google Drive, Baidu) | Découpage et nombre d'images gradées à vérifier après téléchargement |
| [Messidor-2](https://www.adcis.net/en/third-party/messidor2/) (France) | 1 748 (d'après l'article) | Recherche et enseignement, gratuit ; usage commercial accordé le 23 déc. 2026 | Formulaire sur le site | Petite ; gradation fournie par des tiers |
| [IDRiD, gradation](https://idrid.grand-challenge.org/Data/) (Inde) | 516 (413 entraînement, 103 test) | CC BY 4.0 | IEEE DataPort, compte gratuit | Seule licence ouverte, mais petite ; les 81 images de segmentation déjà utilisées en font probablement partie (non précisé) : à exclure |

Sources consultées le 11 novembre 2026 (pages ci-dessus). Les tailles de DDR et de
Messidor-2 viennent des articles, pas de fichiers téléchargés.

> **Mise à jour du 13 novembre 2026 :** DDR fait partie du pré-entraînement de
> RETFound-Green ; elle ne compte plus comme confirmation indépendante (décision et
> proposition ci-dessous gardées comme trace). Confirmations refaites sur des bases vues
> par aucun des modèles : IDRiD (13 nov.) et Messidor-2 (16 nov., principale), voir le
> [RESULTATS](RESULTATS.md#résultats).

**Décision (12 novembre 2026)** : DDR reste la cohorte de confirmation ;
EyePACS est gardé en complément tant qu'il apporte quelque chose, et ne sera retiré que
s'il devient inutile. Les réserves de son règlement (usage limité à la compétition, voir
plus haut) restent à garder en tête pour toute diffusion.

**Proposition, à valider** : DDR comme cohorte de confirmation principale
(grande, téléchargement libre, aucune image vue par le projet), BRSET en seconde
confirmation si l'accréditation PhysioNet est obtenue. Les deux licences sont non
commerciales à l'origine ; usage commercial accordé le 23 décembre 2026.
Rien n'a été téléchargé ni demandé.

**Mise à jour du 24 décembre 2026** : BRSET abandonnée le 23 décembre (accès PhysioNet non
obtenu). Les confirmations indépendantes se font sur des bases en accès libre (MMRDR,
SUSTech-SYSU, Paraguay), voir [`RESULTATS.md`](RESULTATS.md).

## Questions à trancher

1. ~~Le projet est-il un « projet impliquant une entreprise » au sens de la licence de
   RETFound-Green ?~~ Réglé le 23 décembre 2026 : accord de l'auteur, en entreprise compris.
2. ~~RETFound étant non commercial, quel modèle de base pour un produit vendu ?~~ Réglé le
   23 décembre 2026 : usage commercial accordé par les auteurs.
3. APTOS et EyePACS : retirer les étiquettes publiées dans `results/` (et de l'historique
   git ?), et décider si ces bases peuvent rester dans le projet. Licence d'ODIR.
   **Décision du 1er décembre 2026 : l'historique n'est pas réécrit.** D'anciens
   commits (dont `7371bd6`) contiennent encore des archives APTOS/EyePACS. Le dépôt était public lors de la
   vérification du 28 décembre 2026. Le retrait des archives de la version courante
   n’efface pas les anciennes copies. Faire examiner les droits de diffusion des anciennes
   versions et des 13 archives NPZ encore suivies, dont trois ODIR. Décider avec les
   responsables des données des mesures d’accès et du traitement des copies. Pour les
   partenaires, préparer un export relu et limité aux documents autorisés.
4. ~~Pour la dermatologie : partir de SLICE-3D Permissive ou des jeux CC BY-NC ?~~ Réglé : tête
   apprise sur ISIC 2019 (20 nov.), usage commercial accordé le 23 décembre 2026.
5. MMRDR et SUSTech-SYSU (ajoutées le 29 décembre) : aucune licence affichée sur figshare.
   MMRDR : usage commercial accordé par les auteurs le 30 décembre 2026. SUSTech-SYSU :
   conditions à demander aux auteurs avant un usage commercial.
