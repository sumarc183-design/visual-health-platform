# Visual Health : note de synthèse, jalon J90 (30 janvier 2027)

**Préparation du 29 décembre 2026, mise à jour le 31.** Les chiffres historiques du dépistage servi
concernent V (Green figé). K1 est retenu le 29 décembre pour la version de recherche.
[Décisions du 29 décembre](REPONSE_DEMANDES_23_DEC.md#huit-décisions-du-29-décembre). Recherche sans usage clinique.
J30, J60 et J90 sont les trois jalons du projet ([feuille de route](ROADMAP.md)).

**En bref**

- **La modularité est démontrée sur le plan technique** : trois maladies passent par le même
  socle, et la troisième (glaucome) a été ajoutée sans toucher au code d'inférence.
- **K1 au seuil recommandé** (0,0452, fixé d'avance sur EyePACS) : 91 % à 99 % des cas de
  rétinopathie repérés sur quatre bases externes (MMRDR, Jichi, SUSTech-SYSU, Paraguay), avec
  8,9 à 23,3 fausses alertes pour 100. Bases publiques, sans essai prospectif.
  [Résultats](RESULTATS.md).
- **K1 par patient** signale 443 patients sur 500 sur DeepDRiD, dont 111 à tort.
  Sur Messidor-2, il manque 29 cas sur 423. Une confirmation sur une cohorte inédite reste
  à obtenir. [Résultats et limites](MODEL_CARD.md).
- **Référence V** : sensibilité visée atteinte au seuil servi sur trois bases externes sur
  cinq (Messidor-2, IDRiD après retrait de 43 images communes avec l'entraînement, DeepDRiD), pas au Maroc ni au Japon ; au Maroc, un seuil recalé sur place l'atteint (une centaine de patients y suffit). Prix à payer :
  beaucoup de fausses alertes (spécificité de 0,37 à 0,49 quand la sensibilité est atteinte).
- **Peau** : bons résultats en dermoscopie sur DERM12345, plus faibles sur une population de
  dépistage, et pas d'usage sur des photos ordinaires.
- **Glaucome** : démonstration seulement, critère atteint sur une base sur quatre.

## 1. Ce que J90 demande

J90 demande de **démontrer la modularité** : un même socle (modèles de fondation figés, têtes
linéaires, contrôles, sorties) qui accueille plusieurs indications sans être réécrit, chacune
avec des preuves sur des données externes et des limites écrites. Les jalons précédents :
J30, socle (1er décembre) ; J60, localisation des zones suspectes et score de confiance
(31 décembre).

## 2. Fonctions de la version candidate 1.7.0rc1

| Usage de `predict.py` | Modèle | Statut | Ce que l'option sert |
|---|---|---|---|
| `--dr-screening` | K1 (réentraîné en entier) | servi (version de recherche) | toute rétinopathie, grade ≥ 2 exploratoire par image, option patient sur deux yeux |
| `--skin --dermoscopie` | PanDerm (figé) | servi | lésions de la peau en dermoscopie (8 classes), seuil figé |
| `--glaucoma` | RETFound (figé) | démonstration locale | glaucome, tête apprise sur AIROGS, non distribuée |
| `--explain` | selon la tête | servi | carte d'occlusion ; avec Green, seconde carte des lésions probables (v2 depuis le 10 déc.) |

Les trois indications passent par le même chemin : une entrée du registre des têtes
(`src/pipeline/registry.py`), un contrat (modèle, prétraitement, taille, empreinte du
checkpoint), des seuils liés à la tête par empreinte, le même format de sortie. **La
troisième (glaucome) a été ajoutée le 7 décembre sans modifier le code d'inférence** : seuls le
registre (une entrée, le statut « local ») et les options de `predict.py` ont changé
([MODULARITE.md](MODULARITE.md)).

Chaque prédiction porte un statut (refus pour qualité, type d'image non pris en charge, à
revoir, scores sans décision, analysée) ; le score est présenté comme une sortie du modèle,
non calibrée sur le site, et non comme un risque individuel.

## 3. Les preuves, indication par indication

Statut de preuve : *test interne* (même cohorte), *externe exposé* (autre cohorte vue en
pré-entraînement), *externe indépendant* (autre cohorte, provenance vérifiée). Tous les
résultats viennent de plans fixés avant calcul et de passages uniques ; ceux du 8 décembre
(PAPILA recalé, HYGD, tête v2 sur Chákṣu) ont été fixés par l'auteur, sans validation externe avant le calcul ; ils sont gardés avec
cette mention (accord le 9 décembre).

### Rétinopathie diabétique (tableau de référence V)

| Base (pays) | Statut | Sensibilité au seuil servi | Spécificité |
|---|---|---|---|
| Messidor-2 (France), 1 744 images | externe indépendant | 0,832 [0,802 ; 0,859] | 0,41 |
| IDRiD (Inde), 473 images après retrait de 43 images communes avec l'entraînement | externe, même ville que RFMiD, appareil en commun | 0,952 [0,928 ; 0,975] | 0,49 |
| DeepDRiD (Chine), 2 000 images | externe indépendant | 0,946 [0,928 ; 0,961] | 0,47 |
| **FDR26 (Maroc), 2 999 images** | externe indépendant | **0,621 [0,598 ; 0,644]** | 0,82 |
| FDR26, seuil recalé sur la moitié des patients | adaptation locale, testée sur les autres patients du même site | **0,874 [0,853 ; 0,895]** | 0,37 |
| **Jichi (Japon), 5 384 images** | externe indépendant | **0,758 [0,735 ; 0,780]** | 0,67 |

- **Critère de dépistage** (borne basse de la sensibilité ≥ 0,80) : atteint sur Messidor-2,
  IDRiD et DeepDRiD, **non atteint sur FDR26 ni sur Jichi** au seuil servi ; atteint sur FDR26
  après recalage.
- **Jichi (17 décembre)** : 94 % des formes avancées repérées, les oublis sont surtout des formes
  simples. Le seuil local remonte la sensibilité par patient à 0,904, mais **ajoute** 10 fausses
  alertes pour 100 examens ; le recalage des probabilités fonctionne (ECE 0,103 → 0,032)
  ([plan et résultat](plans/jichi.md)).
- **Face à un modèle classique, sur Jichi (20 décembre)** : pas de supériorité. Un ConvNeXt-Tiny
  réentraîné classe mieux (AUROC 0,906 contre 0,803, écart −0,103 [−0,127 ; −0,081]) et donne
  22 fausses alertes pour 100 examens à sensibilité 0,90, contre 38 ; adapté avec 50 à tous les
  patients du centre, il monte à 0,905 à 0,922. Aucun écart démontré face à DINOv2-B figé
  ([plan et résultat](plans/valeur_ajoutee.md)).
- **RETFound-Green entièrement adapté (G, 23-24 décembre)** : mieux que V (étape 1 : +0,035 d'AUROC en moyenne sur cinq bases déjà lues), mais sur MMRDR, base jamais lue, les deux critères ne sont pas atteints : spécificité +0,095 au lieu de +0,10, et AUROC sous le modèle classique (0,906 contre 0,954). G n'est pas servi ([plan et résultats](plans/adaptation_green.md)).
- **K1 au seuil fixé sur EyePACS.** Par rapport à V, les fausses alertes diminuent sur
  [MMRDR, Jichi et SUSTech-SYSU](plans/k1_depistage.md). Au [Paraguay](plans/k1_paraguay.md)
  elles augmentent de 17,4 à 21,7 pour 100 images, avec une sensibilité de 0,977 contre 0,908.
  Sur les 719 images réservées après réglage sur 718 autres, le seuil local de K1 réduit
  les fausses alertes de 160 à 23 et augmente les omissions de 6 à 37 par rapport au seuil
  fixe de K1. [Analyse exploratoire appariée](../results/k1_paraguay_apparie.json) par image,
  sur une base déjà lue. La sensibilité passe de 0,983 à 0,898. On a donc décidé le 30 décembre
  que le seuil recommandé est le seuil fixé d'avance : il manque le moins de cas, au prix de
  fausses alertes. Le seuil local reste possible, sans être recommandé.
- **Correction du 16 décembre** : 43 des 516 images d'IDRiD figurent aussi dans l'entraînement
  RFMiD. Avec elles, la sensibilité était de 0,957 ; la conclusion ne change pas. Aucun doublon
  de ce type sur Messidor-2, DeepDRiD et FDR26
  ([résultats](../results/doublons_confirmations_retine.json)).
- **Choix du modèle** : RETFound-Green bat RETFound sur trois bases sur quatre, les trois indépendantes
  (Messidor-2 +0,080, DeepDRiD +0,035, FDR26 +0,073 d'AUROC ; pas d'écart sur IDRiD).
- **Le seuil ne se transporte pas toujours** : il tient sur trois bases, pas au Maroc ni au
  Japon. Au Maroc, recalé sur les images du site (même règle, sans toucher au modèle), il retrouve la sensibilité
  visée ; **sur ce site, une centaine de patients annotés suffit** (99 % des tirages ≥ 0,80)
  ([adaptation](plans/adaptation_fdr26.md)).
- **Coût des alertes**, décision par patient (deux yeux) : pour 100 examens, 68 alertes et
  9 cas ratés sur Messidor-2, 76 et 5,6 sur DeepDRiD, à la prévalence de ces bases.
- **Calibration de V.** L’ECE après recalage reste supérieure à la cible de 0,05 sur
  Messidor-2 (0,075). Elle passe sous 0,05 sur DeepDRiD, IDRiD et Jichi.
  Le [recalage v3](guide/prediction.md#probabilité-et-seuil-recalés-sur-un-site) exige pour
  activer un seuil un second lot de patients et des critères définis avant l’analyse.
- **Calibration de K1 (29 décembre, passage unique).** Score brut sous 0,05 d'ECE sur trois bases
  sur six (MMRDR, SUSTech-SYSU, Paraguay), au-dessus sur DeepDRiD, Messidor-2 et Jichi ; un recalage
  global appris sur EyePACS ne remplit pas le critère (meilleur sur trois bases, moins bon sur trois). Un recalage sur le site ramène les cinq bases testées sous
  0,05, avec une amélioration nette sur trois. Le score reste affiché comme un score, pas comme une
  probabilité ([plan et résultat](plans/k1_calibration.md)).

### Peau (dermoscopie)

- DERM12345 (Turquie, externe) : AUROC mélanome **0,947 [0,930 ; 0,962]**, sensibilité 0,92,
  spécificité 0,80.
- ISIC 2020 (population de dépistage) : AUROC 0,811 [0,788 ; 0,829], **critère non atteint** ;
  sensibilité 0,49 au seuil figé.
- Hors dermoscopie, le modèle ne marche pas : photos de téléphone (PAD-UFES-20) 0,594 ;
  photos cliniques (DDI) 0,583. L'usage est donc limité à la dermoscopie, déclarée par
  l'utilisateur. La dermoscopie sur peau très foncée n'a pas pu être évaluée.

### Glaucome (3e indication démontrée)

- ODIR (Chine, externe indépendant pour RETFound) : AUROC **0,849 [0,818 ; 0,880]**, critère
  atteint ; sensibilité 0,86 au seuil gelé.
- PAPILA (Espagne) : 0,828 [0,770 ; 0,886], critère secondaire non atteint ; seuil non
  transposable (sensibilité 0,29).
- **HYGD (Israël, 747 images, externe indépendant) : 0,764 [0,711 ; 0,813], critère non
  atteint** ; sensibilité 0,74 et spécificité 0,66 au seuil gelé.
- Seuil recalé sur le site : sensibilité 0,874 [0,802 ; 0,941] sur PAPILA et 0,898
  [0,868 ; 0,928] sur HYGD, critère atteint sur les deux, mais spécificité de 0,44 et 0,36.
- **Chákṣu (Inde, 1 345 images, avis d'experts sur photo) : 0,650 [0,604 ; 0,694]**, sensibilité
  0,24 au seuil gelé.
- **Essai d'amélioration sans succès** : une tête v2, apprise sur quatre bases (AIROGS, ODIR, PAPILA,
  HYGD) et choisie avant d'ouvrir Chákṣu, y obtient 0,650 [0,612 ; 0,695], soit un gain de +0,001
  [−0,023 ; +0,026]. Elle n'est pas retenue ([plan et résultat](plans/glaucome_v2.md)).
- **Lecture : le glaucome démontre la modularité technique du socle, pas une généralisation
  externe robuste.** Une nouvelle tête s'ajoute sans modifier le socle d'inférence. Mais le critère
  (borne basse de l'AUROC ≥ 0,80, fixé avant calcul) est atteint sur ODIR seulement : HYGD (0,711)
  et Chákṣu (0,604) restent en dessous, et la tête v2 n'améliore pas Chákṣu. Le palier à 0,75,
  ajouté le 8 décembre après lecture des résultats de HYGD, n'est rapporté qu'à titre indicatif et
  n'appuie aucune conclusion.
- **Suite** : plus d'essai d'amélioration sur les bases déjà consultées ; reprise seulement avec
  un jeu de test indépendant jamais lu et un plan figé avant calcul.
- Tête non distribuée (clause « pas de modification » d'AIROGS, question posée aux auteurs le
  3 décembre) : démonstration locale.

### Localisation des zones suspectes (`--explain`)

| Base | Statut | Seconde carte, v1 (lésions probables) | Carte d'occlusion |
|---|---|---|---|
| TJDR (Chine), 104 images | externe indépendant | **0,835** | 0,741 |
| IDRiD test (Inde), 27 images | test interne, aveugle pour Green | **0,859** | 0,657 |
| DDR (Chine), 757 images | externe exposé | **0,855** | 0,673 |

AUROC au pixel contre l'union des lésions. **La seconde carte de ce tableau est la v1, remplacée
depuis par la v2** (voir plus bas). La seconde carte montre où sont probablement les
lésions, pas ce qui fait monter le score ; les microanévrismes ne sont pas tranchés sur TJDR.
La v1 localise mais ne détecte pas : sur des images sans rétinopathie (Messidor-2, 9 décembre,
analyse courte), une image saine sur deux a au moins une case à 0,5 ou plus, et son score sépare
images saines et rétinopathies modérées ou plus avec une AUROC de 0,813 [0,784 ; 0,839], critère
≥ 0,80 non atteint ([résultat](plans/carte_lesions_images_saines.md)).

Depuis le 10 décembre, la seconde carte servie est une **v2**, apprise aussi sur 134 rétines
saines d'IDRiD : une case n'est colorée qu'au-dessus d'un plancher (0,4725) et seulement si la
tête de dépistage est positive ([plan et résultat](plans/carte_lesions_v2.md)). Test unique :
détection sur DeepDRiD 0,894 [0,874 ; 0,912], critère atteint ; localisation sur TJDR 0,821
contre 0,835 pour la v1, écart −0,014 [−0,023 ; −0,005], limite de −0,02 manquée de 0,003. La
servir est une décision prise après lecture du résultat, soumise et acceptée, la perte étant très
faible. Le plancher ne se transpose pas : sur DeepDRiD, avec l'affichage servi (plancher et tête
positive), 26 % des images saines ont au moins une case colorée, contre 90 % des rétinopathies
modérées ou plus.

**Confirmation sur FDR26 (Maroc, 11 décembre, base jamais utilisée pour la carte)** : la v2 détecte
mieux que la v1 les rétinopathies modérées ou plus, 0,870 [0,854 ; 0,887] contre 0,851, écart
apparié +0,019 [+0,009 ; +0,028] ; elle reste servie. Deux limites : elle ne distingue pas les
stades légers (AUROC 0,507, moins bien que la v1), et l'affichage servi ne colore rien sur 31 %
des rétinopathies modérées ou plus. Une planche sans couleur ne veut donc pas dire que l'œil est
sain ([plan et résultat](plans/carte_lesions_v1_v2_fdr26.md)).

### Qualité d'image

Détecteur appris (DeepDRiD) validé sur DDR : 67 % des images illisibles signalées, 17 % de
fausses alertes ; il avertit, ne bloque pas.

## 4. Ce qui ne se transfère pas, et ce que cela implique

- **Les seuils** : FDR26 et Jichi (dépistage), PAPILA (glaucome), ISIC 2020 (mélanome). D'où la
  procédure d'adaptation au site, mesurée sur FDR26, PAPILA et HYGD ([ADAPTATION_SITE.md](ADAPTATION_SITE.md)).
  Pour la rétinopathie avec K1, on a décidé le 30 décembre de garder le seuil fixé d'avance : le site
  vérifie la charge de relecture, sans recaler le seuil.
- **Le classement lui-même, pour le glaucome** : l'AUROC va de 0,849 (ODIR) à 0,650 (Chákṣu).
  Recaler le seuil ne corrige pas cela, et apprendre sur plus de bases n'a pas suffi.
- **La calibration** : un score n'est pas une probabilité sur un nouveau site.
- **L'avantage d'un grand modèle, figé ou adapté** : sur Jichi, MMRDR et SUSTech-SYSU, un modèle
  classique réentraîné fait mieux que V ; RETFound-Green adapté reste en dessous.
  En peau, PanDerm et un modèle classique réentraîné font jeu égal sur DERM12345 (0,947 contre 0,929,
  écart non démontré) ([plan et résultat](plans/valeur_ajoutee_peau.md)), puis sur 17 671 dermoscopies
  jamais lues, où l'avantage de PanDerm sur les fausses alertes ne se retrouve pas (23,8 contre 24,9
  pour 100, écart non démontré) ([démonstration](plans/valeur_ajoutee_peau_isic_inedit.md)).
  Le socle apporte la modularité, pas une meilleure précision.
- **Le type d'image** : la peau hors dermoscopie ; le logiciel ne sait pas reconnaître seul
  une dermoscopie d'une photo ordinaire.
- **La tête glaucome** reste locale.

## 5. Choix de la 3e indication

**Le 11 décembre 2026, on a décidé de retenir le glaucome sans attendre l'échéance du 15**, aucune
donnée n'étant accordée à ce jour. Si une collaboration en fournit avant J90, ce choix sera
réexaminé ; la confirmation finale se fait à J90, le 30 janvier 2027.

| Critère | Glaucome | Rempli ? |
|---|---|---|
| Accès aux données | AIROGS Lite, ODIR, PAPILA, HYGD et Chákṣu disponibles | oui |
| Modèle figé adapté | RETFound, déjà dans le socle | oui |
| Validation externe possible | faite sur quatre bases ; critère d'AUROC atteint sur une seule (ODIR) | possible, mais résultat faible |

Ce choix appuie une **démonstration de modularité technique** : une nouvelle tête s'ajoute sans
modifier le code d'inférence. Il ne montre pas une généralisation externe robuste (section 3).
Ses autres limites : seuil à recaler par site, tête non distribuée tant que la clause « pas de
modification » d'AIROGS n'est pas tranchée, sujet déjà très étudié.

Les autres pistes restent des suites possibles :

| Piste | État de l'accès | Ce qui manque |
|---|---|---|
| Fabry (OCT, Université de Pékin) | collaboration acceptée, protocole envoyé le 30 novembre, sans réponse depuis | données, témoins sains, seconde base pour la validation |
| TSA (rétine) | Yonsei a refusé ; CUHK relancée le 30 novembre, sans réponse | toutes les données |
| Prééclampsie (rétine) | Sun Yat-sen, King's College London et DASH sollicités, rien d'accordé ; Arizona fermée | toutes les données |
| Anémie (rétine) | demandes envoyées le 7 décembre, rien d'accordé | toutes les données |
| Marfan (OCTA, Semmelweis) | déclinée le 11 décembre : partage d'au moins un an et demi, contact gardé | hors délai de J90 |

Si l'une d'elles aboutit, elle suivra le même chemin : plan validé, passage unique, entrée du
registre.

## 6. Suites proposées après J90

- **Réduire les fausses alertes**, écart principal face à l'existant : quatre pistes proposées
  ([proposition](plans/fausses_alertes.md)). Le 22 décembre, la piste C a été écartée et la piste B
  (une tête plus riche sur le même modèle figé) essayée puis arrêtée : gain moyen d'AUROC de +0,002
  sur cinq bases déjà lues, sous la règle de +0,02 ([plan et résultat](plans/tete_riche.md)). Les
  fausses alertes viennent des représentations figées, pas de la tête. RETFound-Green adapté (23-24
  décembre) ne passe pas les critères sur MMRDR ; le modèle classique K1, à seuil fixé d'avance,
  réduit les fausses alertes sur trois bases dont une jamais lue, mais pas sur une quatrième (Paraguay,
  plus d'alertes, meilleure détection) : **K1 est retenu le 29 décembre, au seuil fixé d'avance, avec une charge de
  relecture vérifiée sur chaque site** ([K1](plans/k1_depistage.md), [Paraguay](plans/k1_paraguay.md)).
- [Pilote rétrospectif K1](PILOTE_K1.md) à convenir avec un site partenaire. Distinguer
  les patients de réglage, de validation et de test. Rapporter aussi les refus.
- **Une indication différenciante** si une collaboration aboutit, par le même chemin que le
  glaucome (plan validé, passage unique, entrée du registre).
- **Glaucome** : pas de nouvel essai sans une autre base de test, jamais lue, et un nouveau plan.

## 7. Ce que la note ne revendique pas

Aucun usage clinique, aucun diagnostic, aucun seuil garanti sur tous les sites ; aucune performance du glaucome
garantie sur un nouveau site, aucune tête glaucome distribuée ; aucune évaluation de la dermoscopie sur peau très foncée.

## 8. Validations impossibles avant J90

Établi le 29 décembre 2026. Ces mesures restent « non évaluées » à J90, faute de données ou
d'accès, et ne sont remplacées par aucune estimation.

| Validation | Pourquoi elle est impossible avant J90 | Ce qui la rendrait possible |
|---|---|---|
| Dépistage par patient sur une cohorte jamais lue | Aucune base publique avec identifiants patient utilisable dans un produit ; Moorfields DR Dataset 005 : demande à INSIGHT, environnement sécurisé, 2 à 6 mois ; SaNMoD : pas de voie d'accès | Un site partenaire ([pilote K1](PILOTE_K1.md)) ou un accès accordé |
| Stade ≥ 2 (« à adresser ») par patient | Même raison ; le repère reste exploratoire par image | Idem |
| Résultats par appareil, âge et sexe pour la rétine | Les bases lues ne donnent ni l'appareil, ni l'âge, ni le sexe ([plan](plans/sous_groupes_phototypes.md)) | Métadonnées d'un site |
| Calibration de K1 sur un site nouveau | Les six bases mesurées ont déjà servi ([calibration](plans/k1_calibration.md)) | Lots de réglage et de test séparés sur un site |
| Relecture clinique des résultats et de la démo | Aucun médecin engagé dans le projet à ce jour | Un référent clinique du site |
| Usage sur un autre poste et sur téléphone | Restauration vérifiée sur ce PC seulement ; aucun téléphone physique testé | Un poste et un téléphone de recette |
