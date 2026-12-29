# Seconde indication : dermatologie (J60)

**État au 29 décembre 2026.** Tête servie : PanDerm P (`--skin --dermoscopie`, depuis le 20 nov.),
dermoscopie seulement ; mélanome 0,947 sur DERM12345, 0,811 sur ISIC 2020. Face à un réseau classique
réentraîné, aucune valeur ajoutée démontrée ([24 décembre](#face-à-un-modèle-classique-sur-derm12345-24-décembre-2026)).
La suite est l'historique, dans l'ordre des analyses.

Note de choix du 8 novembre 2026, avant tout run. Ce n'est pas un avis juridique : les
licences sont recopiées des pages officielles (voir aussi
[DROITS_DONNEES.md](DROITS_DONNEES.md)).

**Proposition** : même protocole que pour le fond d'œil (modèle figé, tête linéaire,
différences appariées), en comparant un modèle spécialisé en dermatologie, **PanDerm**, à
un modèle généraliste sous licence permissive, **DINOv2**, sur **ISIC 2019** puis **ISIC
2024 SLICE-3D Permissive**. Validé par Marc le 9 novembre (avec DINOv2 ViT-L en plus, voir le plan) ; à présenter au tuteur.

## Modèles candidats

RETFound et RETFound-Green sont préentraînés sur la rétine : ils ne conviennent pas.

| Modèle | Préentraînement | Architecture, entrée, embedding | Poids | Licence | Usage en entreprise |
|---|---|---|---|---|---|
| [PanDerm](https://github.com/SiyuanYan1/PanDerm) | Plus de 2 millions d'images de peau, 4 modalités (dermoscopie, clinique, photo du corps entier, histologie) | ViT-L/16 (et ViT-B/16) ; taille non indiquée | Google Drive, accès non vérifié | CC BY-NC-ND 4.0 : « non-commercial academic research purposes » | Accordé par les auteurs le 23 déc. 2026 |
| [Derm Foundation](https://huggingface.co/google/derm-foundation) (Google) | Paires image-texte du web, puis télédermatologie (États-Unis, Colombie) et cancer cutané (Australie) | BiT-M ResNet101x3, 448 px, 6 144 dimensions | Hugging Face, après acceptation des conditions | [Health AI Developer Foundations](https://developers.google.com/health-ai-developer-foundations/terms) | Pas exclu par le texte, mais restrictions sur les dispositifs médicaux et les usages interdits ; statut d'une tête entraînée sur ses embeddings à faire vérifier |
| [MONET](https://github.com/suinleelab/MONET) | 105 550 images de dermatologie et textes de la littérature médicale | CLIP ViT-L/14, 224 px | Téléchargement direct, non vérifié | CC BY-NC-SA 4.0 (dépôt) | Exclu |
| [DINOv2](https://github.com/facebookresearch/dinov2) | 142 millions d'images généralistes, aucune de dermatologie déclarée | ViT-S/B/L/g en patches de 14 px | Téléchargement direct | Apache 2.0 | Possible |

Aucune de ces pages ne publie de résultat sur ISIC 2019 ou SLICE-3D : il faudra mesurer.

## Pourquoi cette proposition

- **PanDerm** est le plus proche de la tâche (dermoscopie et photos du corps entier dans
  son préentraînement), mais sa licence interdit les dérivés (usage commercial accordé par les auteurs le
  23 décembre 2026).
- **DINOv2** est le seul candidat clairement utilisable en entreprise. La comparaison
  montre ce que coûte un modèle généraliste par rapport au spécialiste.
- **Derm Foundation** est une alternative à ajouter si ses conditions conviennent au
  tuteur ; son entrée de 448 px et ses 6 144 dimensions alourdissent le run.
- **ISIC 2019** (25 331 images, 8 diagnostics, CC BY-NC) permet de comparer aux travaux
  publiés ; **SLICE-3D Permissive** (CC BY, identifiants patients fournis) est le seul
  grand jeu compatible avec un usage commercial, mais ce sont des recadrages de photos du
  corps entier, pas de la dermoscopie, et la tâche est binaire.

## Plan retenu (9 novembre, avant tout run)

Validé par Marc le 9 novembre. Script : `scripts/dermatology_analysis.py` (plan dans sa
docstring) ; notebook : `notebooks/kaggle_dermatology_isic2019.ipynb`.

- **Trois modèles figés** : PanDerm-Large (ViT-L/16, spécialisé peau), DINOv2 ViT-L/14
  (généraliste, **même taille** que PanDerm) et DINOv2 ViT-B/14. Sans le ViT-L, un écart
  mêlerait spécialisation et taille du modèle.
- **Mêmes images pour tous** : protocole d'évaluation de PanDerm (petit côté à 256 px,
  recadrage central 224 px, normalisation ImageNet ; PanDerm garde l'écart-type 0,228 de
  son code). Les images ISIC ne sont pas carrées : plus de redimensionnement simple.
- **Même tête** que le reste du projet, 8 classes en un-contre-tous ; AUROC macro
  (principale) et exactitude équilibrée (mesure officielle du challenge) ; test officiel
  sans « UNK », lu une seule fois.
- **Comparaison principale** : PanDerm moins DINOv2 ViT-L, différences appariées,
  bootstrap par lésion et quasi-doublons (repérés sur DINOv2 ViT-L, le test n'ayant pas
  d'identifiant de lésion).

## Vérifications faites (9 novembre)

1. **Implémentation de PanDerm** : leur code (`classification/models/modeling_finetune.py`
   et `builder.py`) a été lu. Leur modèle est un ViT de type BEiT/CAE sans biais de position
   relatif, token de classe après la normalisation finale. Construit ici avec timm et chargé
   en mode strict (seules les 366 clés `encoder.*` du checkpoint CAE sont gardées ; leur
   code charge en `strict=False`). Sur une même entrée, écart maximal de 3,8e-6 avec leur
   implémentation. Empreinte du fichier : `23405e92f853c6f7`.
2. **Images** : le chargement donne les mêmes pixels que leur transformation torchvision
   (`Resize(256)`, `CenterCrop(224)`) sur les six images ISIC de 600 × 450 testées. Ce n'est
   pas une équivalence générale : l'audit du 9 novembre trouve des écarts sur une image
   synthétique de 334 × 200 (arrondis différents). Les trois modèles reçoivent la même
   transformation du projet ; l'effet sur les scores n'est pas quantifié.
3. **Préentraînement de PanDerm** (article, Methods) : 2 149 706 images de 11 sources
   (cohortes MYM et HOP, MMT, NSSI, Edu1 et Edu2, sous-ensemble ISIC 2024, TCGA-SKCM…).
   **ISIC 2019, HAM10000 et BCN20000 n'y figurent pas** ; ce sont des jeux d'évaluation
   de l'article. Réserves : plusieurs sources ne sont pas publiques, un recouvrement
   d'images ne peut donc pas être exclu ; et PanDerm a été évalué par ses auteurs sur
   HAM10000, inclus dans ISIC 2019 : la mesure n'est pas aveugle pour lui.
4. **Sources officielles** : images et CSV depuis l'archive ISIC
   (`isic-archive.s3.amazonaws.com/challenges/2019`, 9,8 Go et 3,8 Go), décompressés au
   fil du téléchargement ; poids PanDerm depuis leur Google Drive.

## Repères publiés

L'article de PanDerm ne donne pas de résultat dédié à ISIC 2019 avec une sonde linéaire
(seule une ablation, protocole non précisé). Sur HAM10000, il rapporte une AUROC de 0,988
(sonde linéaire, Extended Data Table 8) : nos chiffres ne sont pas directement comparables
(autre jeu, autre tête).

## Résultats

Analyse locale du 9 novembre 2026, après extraction des trois caches Kaggle.
Résultats complets : [dermatology_isic2019.json](../results/dermatology_isic2019.json).
Le plan ci-dessus a été conservé : une seule exécution de l'analyse sur le test,
sans sélection de réglages après lecture des résultats.

21 712 images d'entraînement, 3 619 de validation et 6 191 du test officiel, après
exclusion des « UNK ». Les intervalles à 95 % utilisent 1 000 tirages bootstrap
par groupes, communs aux modèles pour les différences appariées. En validation,
les lésions et les quasi-doublons forment 1 990 groupes (3 paires quasi identiques).
Sur le test, aucun quasi-doublon n'est détecté au seuil fixé (cosinus ≥ 0,999 sur
DINOv2-L) : les 6 191 groupes correspondent donc aux images. Sans identifiants de
lésion sur ce test, une corrélation résiduelle entre images reste possible.

### Test officiel

Chaque valeur est suivie de son intervalle à 95 %. Les mesures sont sur l'échelle
0–1 ; l'exactitude équilibrée est la moyenne des rappels des huit classes.

| Modèle figé | AUROC macro | Exactitude équilibrée |
|---|---|---|
| PanDerm-Large | 0,918 [0,912 ; 0,923] | 0,501 [0,480 ; 0,522] |
| DINOv2 ViT-L/14 | 0,881 [0,874 ; 0,888] | 0,439 [0,421 ; 0,459] |
| DINOv2 ViT-B/14 | 0,872 [0,864 ; 0,880] | 0,441 [0,422 ; 0,460] |

L'exactitude équilibrée de 0,44 à 0,50 s'explique en partie par la construction
de la tête : chaque classe est prédite séparément, sans pondération compensant
le déséquilibre des classes, puis la classe au score le plus haut est retenue
(argmax). Les classes rares sont donc peu choisies : le dermatofibrome (DF,
91 images du test) est prédit sur 52 à 84 images selon le modèle, et les lésions
vasculaires (VASC, 104 images) sur 41 à 44 images. Cela pénalise leurs rappels et
la moyenne des rappels. L'AUROC macro, qui évalue le classement des scores par
classe sans cette décision par argmax, reste la mesure principale ; cette
explication ne modifie ni la tête ni l'analyse.

| Différence appariée | AUROC macro | Exactitude équilibrée |
|---|---|---|
| **PanDerm − DINOv2-L (principale)** | **+0,037 [+0,030 ; +0,043]** | **+0,061 [+0,040 ; +0,084]** |
| PanDerm − DINOv2-B | +0,046 [+0,040 ; +0,053] | +0,059 [+0,039 ; +0,082] |
| DINOv2-L − DINOv2-B | +0,010 [+0,002 ; +0,017] | −0,002 [−0,021 ; +0,019] |

L'intervalle de la comparaison principale exclut zéro : la spécialisation apporte
un gain mesurable dans ce protocole, à taille de modèle comparable. Le passage de
DINOv2-B à DINOv2-L améliore aussi l'AUROC sur le test, sans gain démontré en
exactitude équilibrée. Ces comparaisons secondaires restent distinctes du critère
principal fixé avant le run.

### Gains par classe et validation

Sur le test, PanDerm dépasse DINOv2-L en AUROC sur les huit classes en estimation
ponctuelle. Les gains les plus élevés concernent SCC, BKL, VASC et AK ; le plus
faible concerne DF, dont l'intervalle inclut zéro : aucun gain n'est démontré
pour cette classe seule.

| Classe | PanDerm − DINOv2-L, AUROC [IC à 95 %] |
|---|---|
| Mélanome (MEL) | +0,030 [+0,021 ; +0,039] |
| Nævus (NV) | +0,016 [+0,011 ; +0,021] |
| Carcinome basocellulaire (BCC) | +0,023 [+0,016 ; +0,029] |
| Kératose actinique (AK) | +0,046 [+0,028 ; +0,063] |
| Kératose bénigne (BKL) | +0,058 [+0,042 ; +0,075] |
| Dermatofibrome (DF) | +0,007 [−0,016 ; +0,026] |
| Lésions vasculaires (VASC) | +0,048 [+0,019 ; +0,081] |
| Carcinome épidermoïde (SCC) | +0,066 [+0,041 ; +0,093] |

La validation va dans le même sens : PanDerm dépasse aussi DINOv2-L en AUROC
macro, avec **+0,038 [+0,021 ; +0,055]**. Cette concordance renforce le constat,
sans remplacer la comparaison principale sur le test officiel.

### Contrôle ajouté après le run : images jamais notées

Trouvé le 9 novembre en examinant le routeur de modalité : le fichier officiel du test
marque 78 des 6 191 images avec `score_weight = 0` et `validation_weight = 0`. Elles ne
comptent dans aucun score du challenge ; au moins l'une d'elles est un dessin, pas une
lésion. Un poids nul ne prouve pas que les 78 soient inutilisables. Recalcul sur les scores
archivés, sans réentraînement :

| Images du test | PanDerm − DINOv2-L, AUROC macro |
|---|---|
| Toutes (6 191, plan fixé avant le run) | +0,037 [+0,030 ; +0,043] |
| Sans les 78 jamais notées (6 113) | +0,037 [+0,030 ; +0,044] |
| Score final officiel seulement (5 920) | +0,038 [+0,031 ; +0,044] |

La conclusion ne change pas. Le résultat principal reste celui du plan.

**Comparabilité avec le classement officiel** : notre mesure porte sur 8 classes sans
pondération, hors « UNK ». Le challenge note 9 catégories (dont une hors cible) et applique
des poids ([évaluation ISIC 2019](https://challenge.isic-archive.com/landing/2019/),
[code de calcul](https://github.com/ImageMarkup/isic-challenge-scoring/blob/master/isic_challenge_scoring/classification.py)).
Nos chiffres ne se comparent donc pas directement au classement officiel.

### Réserves et traçabilité

- Il s'agit d'une sonde linéaire sur des modèles figés, pas d'un ajustement complet
  ni d'une validation clinique. L'écart ne permet pas d'isoler causalement le seul
  contenu du préentraînement : architectures et méthodes de préentraînement diffèrent.
- Un recouvrement avec le préentraînement de PanDerm reste possible, ses sources
  n'étant pas toutes publiques. HAM10000, inclus dans ISIC 2019, a déjà servi à
  l'évaluer : cette mesure n'est pas aveugle pour PanDerm.
- Les intervalles reflètent le rééchantillonnage des groupes d'évaluation, pas la
  variabilité entre plusieurs entraînements de la tête.
- Code d'analyse : `5b2292c`, enregistré `5b2292c-dirty` dans le JSON car seul
  `.gitignore` avait été modifié pour protéger les caches, journaux et scores locaux.
  Python 3.12.7, NumPy 1.26.4, scikit-learn 1.9.1, torch 2.2.2 et timm 1.0.30.
- Empreintes déclarées dans les caches : PanDerm `23405e92f853c6f7`, DINOv2-L
  `0d3a8369d3cb28e6`, DINOv2-B `388c468b37acb34e`. Celle de PanDerm correspond à
  l'empreinte attendue. Les poids DINOv2-B sont présents dans
  `third_party/dinov2/dinov2_vitb14_timm.pth`, avec une empreinte locale
  `ba7954cb2db99604`, différente de celle du fichier du run Kaggle. Les poids ont
  été réenregistrés sur Kaggle : deux sérialisations des mêmes tenseurs ne donnent
  pas nécessairement le même fichier ni la même empreinte. Cette différence ne
  démontre donc pas une différence de poids ; leur équivalence n'a pas été vérifiée
  par comparaison des tenseurs. L'empreinte DINOv2-L n'est pas vérifiée contre un
  fichier de poids local.
- Contrôles : archive ZIP intègre ; mêmes 31 522 clés uniques dans les trois
  caches, embeddings finis ; cohérence des moyennes macro, différences, intervalles
  et dimensions des scores ; 7 tests ciblés ISIC/analyse réussis ; lint et format
  vérifiés sur `src`, `scripts` et `tests`. La suite complète n'a pas été relancée.
  Aucun nouvel entraînement ni nouvelle évaluation du test pour ces contrôles.
- Le fichier local `results/dermatology_isic2019.npz` reste ignoré par Git ; son
  éventuel partage nécessite l'accord de Marc.

## Faisabilité sur SLICE-3D Permissive (11 novembre 2026)

Plan fixé avant le run (`scripts/slice3d_feasibility.py`, commit `46765c9`) : seule grande
base de peau compatible a priori avec un usage commercial (CC BY / CC0), recadrages de
photos du corps entier, cible = malin. Pas d'identifiant patient : découpage par centre.
DINOv2-B figé, régression logistique à classes équilibrées. PanDerm écarté (son
préentraînement inclut une partie d'ISIC 2024). Échantillon : tous les malins, bénins
tirés au hasard. Le JSON porte `1875905` : un commit de documentation (droits d'ODIR) a
eu lieu pendant le run, le code est celui de `46765c9`.

| | Malins / bénins | AUROC [IC 95 %] | AUC partielle, sensibilité ≥ 80 % (0 à 0,2) |
|---|---|---|---|
| Centres d'apprentissage (MSK, Queensland), validation croisée | 255 / 4 000 | 0,836 [0,809 ; 0,862] | 0,089 [0,074 ; 0,108] |
| Centres jamais vus (ACEMID, Athènes) | 39 / 2 000 | 0,758 [0,662 ; 0,842] | 0,057 [0,025 ; 0,108] |

**Lecture** : un modèle généraliste utilisable en entreprise sépare en partie les lésions
malignes sur ces photos (le hasard donne 0,5 et 0,02), mais perd nettement d'un centre à
l'autre (0,836 → 0,758), avec un intervalle large faute de cas malins (39). Sur cette
tâche, la mesure officielle à haute sensibilité reste basse : on est loin d'un outil de
tri. Exploratoire : sonde linéaire, plusieurs images d'un même patient possibles dans un
centre (validation croisée optimiste).

## Tête peau servie : PanDerm P (20 novembre 2026)

**Décision du tuteur (20 nov.)** : servir P, PanDerm-Large appris sur ISIC 2019 seul,
avec le seuil « sensibilité » choisi sur la validation ISIC 2019, et la présenter comme
**aide en dermoscopie**, pas comme outil de dépistage. `predict.py --skin --dermoscopie` la
charge : depuis le 2 décembre, la déclaration `--dermoscopie` est obligatoire (périmètre
limité à la dermoscopie, [plan](plans/declaration_dermoscopie.md)).

`heads/isic2019_panderm_head.pt` (`scripts/save_panderm_skin_head.py`) : la tête est
réapprise comme dans les études (graine 42). Son empreinte est celle de la tête archivée,
elle redonne exactement les scores archivés de validation et de test ISIC 2019, et le
seuil du mélanome est celui de l'étude (0,0612). La chaîne complète de `predict.py`
(image → score) redonne les scores archivés à 3×10⁻⁶ près sur 5 images du test. Seuils
par classe : `results/decision_isic2019_panderm.json`, liés à la tête.

| Mélanome, seuil « sensibilité » (0,0612) | Sensibilité | Spécificité |
|---|---|---|
| Test ISIC 2019 (même source) | 0,957 | 0,539 (VPP 0,36) |
| **DERM12345 (externe)** | **0,922** | **0,803** |
| Reste d'ISIC 2020 (dépistage, 1,8 % de mélanomes) | 0,486 | 0,914 |

AUROC du mélanome sur DERM12345 : 0,947 [0,930 ; 0,962] (critère J90 atteint). En
dépistage de population, ce seuil ne repère qu'un mélanome sur deux : d'où l'usage limité
à la dermoscopie. Le routeur de modalité reste DINOv2-B. L'ancienne tête DINOv2-B (ci-dessous)
reste disponible avec `--head`.

**Sous-groupes (26 nov., plan validé avant calcul,
[résultats](plans/sous_groupes_phototypes.md#résultat-passage-unique-du-26-novembre-2026))** :
tête validée sur des images de dermoscopie seulement, pas sur des photos cliniques ou de smartphone. Sur des photos de smartphone (PAD-UFES-20, 2 298 photos), la tête peau repère mal les cancers : AUROC 0,594 [0,567 ; 0,622], contre 0,924 pour une tête apprise sur ces photos ([résultat du 30 novembre](plans/photos_cliniques.md#résultat-passage-unique-du-30-novembre-2026)). Mélanome moins bien classé chez les patients de 40 ans ou moins : AUROC 0,764 contre 0,900 pour les autres patients sur MILK10k (52 mélanomes ; écart −0,136 [−0,221 ; −0,062]), 0,872 contre 0,916 sur ISIC 2019 (227 mélanomes ; −0,043 [−0,070 ; −0,017]). Sur peau plus foncée (classes 0 à 2 de `skin_tone_class`, une estimation fournie avec MILK10k, pas un phototype mesuré) : 0,793 contre 0,897 (137 mélanomes ; −0,103 [−0,149 ; −0,058]). Peau très foncée (DDI, photos cliniques, phototypes V-VI) : évaluée sur 207 images dont 48 malignes, sans écart démontré avec les phototypes I-II (AUROC malin contre bénin 0,570 [0,471 ; 0,665] contre 0,543 [0,458 ; 0,636] ; écart +0,028 [−0,110 ; +0,162], IC large). Sur ces photos cliniques, la tête classe à peine mieux que le hasard dans tous les groupes (0,583 [0,532 ; 0,634]) : la dermoscopie sur peau très foncée reste non évaluée ([résultat du 30 novembre](plans/photos_cliniques.md#résultat-passage-unique-du-30-novembre-2026)). Une tête apprise sur des photos de smartphone (PAD-UFES-20) ne se transpose pas non plus aux photos cliniques de DDI (AUROC 0,641 [0,593 ; 0,691], critère non atteint ; [résultat du 1er décembre](plans/tete_photo.md#résultat-passage-unique-du-1er-décembre-2026)). Aucun écart cohérent selon le sexe. Formulation revue d'après la relecture du
dermatologue du 30 novembre ([plan](plans/relecture_dermatologue.md#résultat-lecture-du-30-novembre-2026)).

**Zone « à revoir » (26 nov., plan validé avant calcul,
[résultat](plans/score_de_confiance.md#résultat-passage-unique-du-26-novembre-2026))** :
`predict.py --skin --dermoscopie --review-band` (désactivée par défaut) signale un score de mélanome
proche du seuil. Sur MILK10k, 6,4 % des lésions (336 sur 5 240, score à moins de 0,2524 du seuil en logit) sont signalées, dont 19 mélanomes que le
seuil seul aurait manqués ; hors de cette zone, sensibilité 0,829 contre 0,802 et
spécificité 0,863 contre 0,843. La décision affichée ne change pas. Calibration du
mélanome sur MILK10k : ECE 0,022.

## Tête « peau » du socle (12 novembre 2026)

*Tête servie jusqu'au 20 novembre 2026, remplacée par PanDerm P (ci-dessus).*

`heads/isic2019_dinov2b_head.pt` : DINOv2-B figé, même tête et mêmes réglages que
l'analyse du 9 novembre, entraînée sur le découpage d'entraînement d'ISIC 2019
(`scripts/save_skin_head.py`). Elle redonne les scores archivés de validation et de test
à 2×10⁻⁷ près : aucune nouvelle mesure. Utilisable dans `predict.py`.

**Seuils (13 novembre 2026)** : choisis sur la validation ISIC 2019 et appliqués une seule
fois au test (`scripts/skin_decision_thresholds.py`, plan fixé avant calcul,
`results/decision_isic2019_dinov2b.json`, liés à la tête). Au test (même source que
l'apprentissage, pas de validation externe en dermoscopie) :

| Classe | F1 : sensibilité / spécificité / VPP | Dépistage : sensibilité / spécificité / VPP |
|---|---|---|
| MEL (mélanome) | 0,75 / 0,84 / 0,56 | 0,94 / 0,45 / 0,32 |
| BCC | 0,69 / 0,89 / 0,54 | 0,85 / 0,79 / 0,43 |
| SCC | 0,27 / 0,99 / 0,38 | 0,93 / 0,50 / 0,05 |
| NV | 0,83 / 0,85 / 0,79 | 0,83 / 0,85 / 0,79 |
| AK | 0,17 / 0,98 / 0,33 | 0,87 / 0,68 / 0,15 |
| BKL | 0,37 / 0,92 / 0,37 | 0,87 / 0,46 / 0,16 |
| DF | 0,25 / 1,00 / 0,79 | 0,89 / 0,78 / 0,06 |
| VASC | 0,26 / 0,99 / 0,39 | 0,87 / 0,71 / 0,05 |

Lecture : en dépistage, 94 % des mélanomes sont signalés, mais seuls 32 % des
signalements sont des mélanomes. Pour les classes rares (SCC, DF, VASC), le seuil F1 en
rate la plupart et le seuil dépistage donne surtout des fausses alertes (VPP ≤ 0,06) :
ces décisions ne sont utiles qu'en tri vers un dermatologue.

**Contrôle qualité (13 novembre 2026)** : flou mesuré au centre de l'image (variance du
Laplacien, petit côté ramené à 512 px, carré central de 256 px pour éviter le bord noir du
dermatoscope), seuil au 2e percentile de l'apprentissage ISIC 2019 (6,33 ;
`scripts/calibrate_skin_quality.py`, plan fixé avant calcul,
`results/skin_quality_calibration.json`). Sur 500 images du test : 3,2 % d'images
d'origine signalées, 98,6 % / 100 % / 100 % des images floutées à sigma 2 / 4 / 8 px
détectées : critère atteint (≥ 0,80 à sigma 4, fausses alertes ≤ 5 %). Le flou sigma 4
fait perdre à la tête de 0,02 (NV) à 0,10 (AK) d'AUROC, 0,05 pour le mélanome
(0,890 → 0,841) : le contrôle est actif dans `predict.py` pour la peau (avertissement ;
refus avec `--reject-unusable`). Limites : flou synthétique, exposition non contrôlée.

**Validation externe sur ISIC 2020 (13 novembre 2026)** : 33 126 dermoscopies, 2 056
patients, 584 mélanomes (1,8 %), tête inchangée (`scripts/isic2020_external.py`, plan
fixé avant téléchargement, `results/isic2020_external.json`). Aucun quasi-doublon des
images d'apprentissage ISIC 2019 détecté.

| Mélanome | Résultat |
|---|---|
| AUROC [IC 95 %, patients] | 0,788 [0,765 ; 0,808] (0,874 au test ISIC 2019) |
| Seuil F1 : sensibilité / spécificité / VPP | 0,51 [0,47 ; 0,56] / 0,88 / 0,07 |
| Seuil dépistage : sensibilité / spécificité / VPP | 0,85 [0,82 ; 0,88] / 0,50 / 0,03 |

Critère (borne basse ≥ 0,80) **non atteint** : le classement du mélanome se transpose
moins bien à une autre période et d'autres patients, même en dermoscopie et dans des
centres en partie communs. La tête peau reste limitée à sa source ; en dépistage, 85 %
des mélanomes sont signalés, mais 3 signalements sur 100 seulement en sont (prévalence
1,8 %). Routeur : aucune image envoyée en fond d'œil (IC exact ≤ 0,011 %).
Réserves : images redimensionnées à 256 × 256 sans garder les proportions (version
Kaggle), ce qui peut aussi masquer des quasi-doublons ; seule la classe MEL est évaluée.

**Contrôle du format (13 novembre 2026)** : la déformation n'explique pas la baisse. Sur
le test ISIC 2019 (6 191 images sans « UNK », recadrées en 3:2), écraser en 256 × 256
comme la version Kaggle ne change pas l'AUROC du mélanome : 0,869 dans les deux cas, écart
+0,000 [−0,007 ; +0,007] (macro −0,003 [−0,009 ; +0,003]). Lecture fixée avant calcul
(`scripts/skin_aspect_control.py`, `results/skin_aspect_control.json`) : la baisse sur
ISIC 2020 est un vrai défaut de transfert (autres patients, autre période), pas un
artefact de format.

**Apprendre aussi sur ISIC 2020, mesure sur MILK10k (13 novembre 2026)** : tête B
apprise sur ISIC 2019 + ISIC 2020, comparée à la tête servie A, sur les 5 240 dermoscopies
de MILK10k (2025, 96 % confirmées par histologie, jamais utilisées ; aucun quasi-doublon).
Plan fixé avant téléchargement (`scripts/skin_transfer_milk10k.py`,
`results/skin_transfer_milk10k.json`).

| MILK10k | A (ISIC 2019) | B (+ ISIC 2020) | B − A [IC 95 %] |
|---|---|---|---|
| **Mélanome (critère)** | 0,842 [0,821 ; 0,862] | 0,859 [0,838 ; 0,878] | **+0,017 [+0,008 ; +0,025]** |
| Carcinome épidermoïde (SCC) | | | +0,038 [+0,026 ; +0,051] |
| Carcinome basocellulaire (BCC) | | | −0,025 [−0,028 ; −0,021] |
| Nævus (NV) | | | −0,039 [−0,047 ; −0,032] |
| Macro, 8 classes | | | −0,007 [−0,012 ; −0,003] |

Critère atteint pour le mélanome, mais au prix des autres classes : BCC, NV, BKL et DF
reculent, et le macro baisse aussi au test ISIC 2019 (−0,007 [−0,010 ; −0,003] ; mélanome
+0,002 [−0,003 ; +0,007]). Cause probable : les 27 124 images « unknown » d'ISIC 2020,
apprises comme négatives pour toutes les classes. Le remplacement prévu au plan n'est pas
appliqué : il échange un gain sur le mélanome et le SCC contre une perte sur le BCC (le
cancer le plus fréquent de MILK10k), décision soumise au tuteur. À noter : sur MILK10k, la
tête A dépasse déjà 0,80 pour le mélanome (0,842), contrairement à ISIC 2020. Routeur :
aucune image envoyée en fond d'œil.

**Contrôle de la cause : sans les « unknown » (13 novembre 2026)** : tête C apprise sur
ISIC 2019 + les 6 000 images d'ISIC 2020 à diagnostic connu
(`scripts/skin_transfer_labeled.py`, plan fixé avant calcul, deuxième utilisation de
MILK10k, `results/skin_transfer_labeled.json`). Hypothèse **réfutée** : sur MILK10k,
C − A donne mélanome −0,008 [−0,017 ; −0,000], BCC −0,022, NV −0,018, macro −0,005
[−0,007 ; −0,002] ; critère non atteint. Le gain sur le mélanome venait justement des
images « unknown », et la perte sur le BCC et les nævus demeure sans elles. Ajouter
ISIC 2020 reste un compromis entre classes ; la tête A reste servie.

**Pourquoi DINOv2-B et pas PanDerm**, meilleur de +0,046 d'AUROC macro : c'est le même
modèle que le routeur de modalité (un seul calcul d'embedding par image), sous licence
Apache 2.0 ; PanDerm (CC BY-NC-ND, 1,4 Go) reste alors l'option de recherche.

**Poids DINOv2-B locaux et poids Kaggle : équivalents.** Sur les 2 659 images ISIC 2019
présentes dans les deux caches (routeur calculé sur le Mac, dermatologie sur Kaggle),
les embeddings ont un cosinus médian de 1,0 (1er centile 0,9999998), contre 0,58 entre
images différentes. La réserve ci-dessus sur les deux empreintes est levée : ce sont
les mêmes poids, sérialisés différemment.

## Tête PanDerm en validation externe (18 novembre 2026)

Plan fixé le 18 nov. avant tout calcul (`scripts/panderm_external.py`, commit `e6894b8`),
après validation au Point du 18-11. Tête P : régression logistique sur PanDerm-Large
figé, apprise sur ISIC 2019 comme la tête servie A (DINOv2-B), sans réglage sur les bases
externes. Critère principal : AUROC du mélanome de P sur ISIC 2020, borne basse ≥ 0,80
(critère de J90). Confirmation : sur MILK10k, écart P − A pour le mélanome, borne basse
> 0. SLICE-3D exclue (ISIC 2024 fait partie du préentraînement de PanDerm). IC par
bootstrap sur les patients (ISIC 2020) ou les lésions (MILK10k) ; aucun quasi-doublon
avec ISIC 2019, aucune image exclue. [Résultats](../results/panderm_external.json).

| AUROC mélanome [IC 95 %] | P (PanDerm) | A (DINOv2-B, servie) | P − A |
|---|---|---|---|
| **ISIC 2020** (33 126 images, 2 056 patients, 584 mélanomes) | **0,811 [0,788 ; 0,829]** | 0,788 [0,765 ; 0,808] | +0,022 [+0,005 ; +0,040] |
| **MILK10k** (5 240 lésions, 450 mélanomes) | 0,886 [0,868 ; 0,903] | 0,842 [0,821 ; 0,862] | **+0,044 [+0,029 ; +0,058]** |
| Test ISIC 2019 | | | +0,036 [+0,027 ; +0,045] |

**Critère principal non atteint** : la borne basse (0,788) reste sous 0,80, même si
l'estimation la dépasse. **Confirmation atteinte** sur MILK10k. PanDerm fait mieux que la
tête servie sur les trois bases ; sur MILK10k, l'écart est positif pour les huit classes
(macro +0,027 [+0,019 ; +0,034] ; DF seule non significative, 52 lésions). Sur ISIC 2020,
au seuil F1 fixé sur la validation ISIC 2019, la sensibilité au mélanome n'est que de
0,159 [0,126 ; 0,193] (spécificité 0,987) ; au seuil « sensibilité », 0,490
[0,443 ; 0,535] (spécificité 0,914, VPP 0,093). Les seuils ne transfèrent pas à la faible
prévalence d'ISIC 2020 (1,8 % de mélanomes).

La tête A reste servie : PanDerm (CC BY-NC-ND) demande un second modèle d'embedding et ne
passe pas non plus le critère de J90.

## Tête PanDerm + ISIC 2020 sur DERM12345 (19 novembre 2026)

Plan fixé le 19 nov. avant tout calcul (`scripts/panderm_derm12345.py`, commit `00883af`),
option B choisie par Marc. Tête Q : même régression logistique sur PanDerm-Large figé,
apprise sur ISIC 2019 + 80 % des patients d'ISIC 2020 (lésions sans diagnostic précis
comptées négatives pour les huit classes) ; les 20 % de patients restants (6 877 images,
113 mélanomes) servent à fixer les seuils (option C). Base externe : DERM12345 (Turquie,
CC BY, 12 345 dermoscopies, 1 627 patients, 400 mélanomes), absente de l'article PanDerm
et des deux bases ISIC. Critère principal (J90) : AUROC du mélanome de Q, borne basse
≥ 0,80. Aucun quasi-doublon avec l'entraînement. [Résultats](../results/panderm_derm12345.json).

| AUROC [IC 95 %] | Q (ISIC 2019 + 2020) | P (ISIC 2019) | Q − P |
|---|---|---|---|
| **DERM12345, mélanome** | **0,953 [0,937 ; 0,967]** | 0,947 [0,930 ; 0,962] | +0,006 [−0,000 ; +0,012] |
| DERM12345, nævus | 0,68 [0,64 ; 0,71] | 0,94 [0,93 ; 0,95] | **−0,263 [−0,297 ; −0,230]** |
| DERM12345, macro | | | −0,040 [−0,044 ; −0,036] |
| MILK10k, mélanome | | | +0,003 [−0,002 ; +0,008] |
| Test ISIC 2019, mélanome | | | +0,000 [−0,003 ; +0,003] |

**Critère principal atteint** (borne basse 0,937), mais P l'aurait atteint aussi : l'ajout
d'ISIC 2020 n'apporte rien de significatif au mélanome. Il **dégrade le nævus** (−0,26) et,
plus faiblement, BCC, SCC et VASC : la plupart des lésions « sans diagnostic précis »
d'ISIC 2020 sont des nævus, comptés négatifs pour cette classe.

Limite : l'AUROC sur DERM12345 (0,95) est bien plus haute que sur ISIC 2020 (0,81). Seules
1 167 lésions de DERM12345 sont confirmées par histologie (tous les cancers, une partie des
lésions bénignes) ; la tâche y est probablement plus facile qu'en dépistage réel. Autre
réserve (relevée le 19 nov. après les résultats) : 12 lésions sont « malignes » sans
diagnostic précis ; le plan les compte négatives pour toutes les classes, mélanome compris.
Si certaines sont des mélanomes, l'AUROC rapportée est plutôt sous-estimée.

Seuils du mélanome de Q sur DERM12345 (3,2 % de mélanomes) :

| Seuil fixé sur | Règle | Sensibilité [IC 95 %] | Spécificité [IC 95 %] | VPP |
|---|---|---|---|---|
| ISIC 2020 (20 % tenus à l'écart) | F1 | 0,805 [0,741 ; 0,868] | 0,931 [0,921 ; 0,940] | 0,28 |
| ISIC 2020 (20 % tenus à l'écart) | sensibilité 0,90 | 0,985 [0,968 ; 0,997] | 0,628 [0,604 ; 0,650] | 0,08 |
| Validation ISIC 2019 | F1 | 0,615 [0,523 ; 0,707] | 0,975 [0,970 ; 0,980] | 0,45 |
| Validation ISIC 2019 | sensibilité 0,90 | 0,910 [0,864 ; 0,950] | 0,859 [0,845 ; 0,873] | 0,18 |

Des seuils fixés à la prévalence d'un dépistage (ISIC 2020) donnent une sensibilité plus
haute qu'avec ISIC 2019, au prix de plus de fausses alertes.

Tête servie : le plan prévoyait de servir Q si le critère était atteint. Vu la perte sur le
nævus, la bascule est suspendue et soumise au tuteur ; la tête A reste servie d'ici là.

### Seuils de P à la prévalence d'ISIC 2020 (19 novembre 2026)

Proposition retenue avec Marc : servir P (ISIC 2019 seul, qui atteint aussi la borne de
0,80 sur DERM12345), décision prise après les résultats de Q. Plan fixé avant calcul
(`scripts/panderm_p_thresholds.py`, commit `7f62d33`) : seuils du mélanome de P choisis sur
les mêmes 20 % de patients d'ISIC 2020 que pour Q, mesures sans critère sur DERM12345 et
sur les 80 % restants d'ISIC 2020 (26 249 images, jamais vues par P).
[Résultats](../results/panderm_p_thresholds.json).

| Seuil fixé sur | Règle | DERM12345 : sens. / spéc. | ISIC 2020 restant : sens. / spéc. |
|---|---|---|---|
| ISIC 2020 | F1 | 0,823 [0,763 ; 0,879] / 0,914 | 0,297 [0,256 ; 0,340] / 0,967 |
| ISIC 2020 | sensibilité 0,90 | 0,998 / 0,322 [0,300 ; 0,343] | 0,860 [0,825 ; 0,893] / 0,511 |
| Validation ISIC 2019 | F1 | 0,680 / 0,964 | 0,157 / 0,988 |
| Validation ISIC 2019 | sensibilité 0,90 | 0,922 [0,885 ; 0,955] / 0,803 | 0,486 [0,435 ; 0,535] / 0,914 |

Parmi les quatre seuils évalués, aucun ne donne un compromis retenu sur les deux bases. Le
seuil « sensibilité » atteint la cible de 0,90 sur les patients qui l'ont fixé, mais ne la
maintient pas sur le reste d'ISIC 2020 : 0,860 [0,825 ; 0,893], borne haute sous 0,90. Il
signale alors à tort la moitié des lésions bénignes (spécificité 0,511), et deux sur trois
sur DERM12345. En dépistage réel (ISIC 2020), P ne sépare pas assez bien les mélanomes
(AUROC 0,81) pour un point de fonctionnement à la fois sensible et spécifique ; le seuil
dépend de la population servie. La VPP est donnée sans IC.

## Face à un modèle classique, sur DERM12345 (24 décembre 2026)

**Peau, face à un modèle classique (24 décembre, DERM12345, passage unique)** : PanDerm figé (tête servie) 0,947 d'AUROC du mélanome, ConvNeXt-Tiny réentraîné sur ISIC 2019 (KP1) 0,929, DINOv2-B figé 0,947 ; aucun écart démontré (P − KP1 +0,017 [−0,007 ; +0,043]). À sensibilité 0,90, PanDerm donne 13,8 fausses alertes pour 100 lésions non mélaniques contre 22,3 pour KP1 (sans verdict) ([plan et résultat](plans/valeur_ajoutee_peau.md)). **Sur 17 671 dermoscopies ISIC jamais lues (1 876 mélanomes, 24 décembre, passage unique), l'hypothèse née de DERM12345 n'est pas confirmée** : à sensibilité 0,90, 23,8 fausses alertes pour 100 non-mélanomes pour PanDerm contre 24,9 pour KP1 (−1,0 [−4,0 ; +1,9]) ; AUROC du mélanome 0,915 contre 0,918 (−0,002 [−0,010 ; +0,006]) : **aucune valeur ajoutée démontrée face au modèle classique**, qui classe mieux l'ensemble des classes (AUROC macro 0,916 contre 0,896, sans verdict) ([plan et résultat](plans/valeur_ajoutee_peau_isic_inedit.md)).

## Photos de smartphone : PAD-UFES-20 (12 novembre 2026)

Plan fixé avant tout calcul (`scripts/pad_ufes20_skin.py`, commit `0eee4a0`). PAD-UFES-20
(Brésil, CC BY 4.0) : 2 298 photos cliniques prises au smartphone, 1 373 patients, six
diagnostics (BCC, SCC, MEL confirmés par biopsie). La tête peau servie à cette date
(DINOv2-B, `heads/isic2019_dinov2b_head.pt`), apprise sur des dermoscopies, est appliquée
telle quelle (PanDerm, servie depuis le 20 novembre, n'a pas été mesurée sur cette base) ; référence : même tête entraînée dans
PAD-UFES-20 (5 plis groupés par patient). IC par bootstrap sur les patients.
[Résultats](../results/pad_ufes20_skin.json).

| PAD-UFES-20 | Tête DINOv2-B ISIC 2019 (transfert) | Tête apprise dans la base (référence) |
|---|---|---|
| AUROC macro, 6 classes | 0,667 [0,648 ; 0,684] | 0,881 [0,866 ; 0,895] |
| AUROC « cancer » (BCC, SCC, MEL) | 0,666 [0,641 ; 0,689] | 0,877 [0,861 ; 0,892] |
| Images biopsiées seulement (1 342), AUROC macro | 0,624 | 0,804 |

Écart transfert − référence : **−0,214 [−0,235 ; −0,196]** (−0,180 [−0,221 ; −0,135] sur
les images biopsiées). Seuls les nævus restent bien reconnus en transfert (0,912) ; BKL
tombe à 0,53, le hasard.

**Lecture fixée à l'avance : la tête apprise sur dermoscopie ne se transpose pas aux
photos de téléphone.** Les embeddings DINOv2-B contiennent pourtant l'information (0,881
avec une tête apprise sur place, estimation optimiste) : c'est la tête qui est liée au
type de photo. L'outil peau doit donc être réservé à la dermoscopie, type déclaré ; un
usage au téléphone demanderait une tête apprise sur des photos de téléphone, puis une
validation sur une autre base.

## Doublons entre bases de test et ISIC 2019 (1er décembre 2026)

Contrôle demandé par le tuteur après les passages uniques du
[plan photos cliniques](plans/photos_cliniques.md) : la tête servie est apprise sur ISIC 2019,
une image de test presque identique à une image d'ISIC 2019 aurait donc été vue à
l'apprentissage. Passage unique (`scripts/doublons_inter_bases.py`,
`results/doublons_inter_bases.json`), sur les représentations PanDerm-Large en cache (même
checkpoint et même transformation, vérifiés).

| Base de test | Images | Fichier identique dans ISIC 2019 | Quasi-doublons (cosinus ≥ 0,999) |
|---|---|---|---|
| DDI | 656 | 0 | 0 |
| PAD-UFES-20 | 2 298 | 0 | 0 |

Aucun recouvrement avec les 31 522 images d'ISIC 2019 du cache. Réserve : les empreintes de
fichier d'ISIC 2019 sont celles enregistrées dans le cache, sans relecture des images ; le
contrôle par cosinus, lui, porte sur toutes les images. Il ne couvre pas le pré-entraînement
de PanDerm (ISIC 2024 et sources privées, non disponibles ici).
