# Plan : dépistage de la rétinopathie sur BRSET (Brésil), seuil et calibration par site

**Statut : proposé et validé par Marc le 17 décembre 2026, avant tout accès aux données : aucune
image ni étiquette ouverte.** Seules la page PhysioNet et les deux articles cités ont été lus. Rien ne
sera calculé avant le commit du script.

## Pourquoi

Le dépistage servi (`predict.py --dr-screening`) a deux défauts mesurés : beaucoup de fausses
alertes (spécificité de 0,41 à 0,49 sur Messidor-2, IDRiD et DeepDRiD) et un seuil qui ne tient pas
partout (FDR26, sensibilité 0,621). [Apprendre sur plus de bases](depistage_multi_sites.md) ne l'a
pas amélioré en moyenne. Les bases déjà lues ne peuvent plus servir à régler quoi que ce soit.

BRSET permet de poser trois questions sur des données jamais vues par le projet :

1. Le dépistage servi tient-il au Brésil, sans rien changer ?
2. Un réglage local réduit-il les fausses alertes sans perdre la sensibilité ?
3. Un recalage local rend-il le score lisible comme une probabilité ?

Chez les diabétiques de BRSET, environ trois quarts n'ont pas de rétinopathie. Les fausses alertes y
seront donc plus parlantes que sur une base enrichie en malades comme FDR26 (17 % d'images saines).

## Données

[BRSET 1.0.2](https://physionet.org/content/brazilian-ophthalmological/1.0.2/), PhysioNet,
27 juillet 2026 ; [article](https://doi.org/10.1371/journal.pdig.0000454) (Nakayama et al., 2024).

| Élément | Ce que disent les sources |
|---|---|
| Taille | 16 266 images, 8 524 patients, 2010-2020, trois centres ophtalmologiques de São Paulo |
| Appareils | Canon CR-2 (65 % des images), Nikon NF505 ou NF5050 selon le passage (35 %) |
| Diabétiques | 2 579, dont sans rétinopathie 1 922, légère 107, modérée 181, sévère 127, proliférante 242 |
| Étiquettes | stade ICDR de 0 à 4, œdème maculaire, autres maladies, quatre critères de qualité |
| Identifiants | patient et œil, donc décision à deux yeux possible |
| Annotation | un seul spécialiste de la rétine, pas de double lecture |

**Réserve sur les effectifs** : l'article écrit « 2 579 patients (15,8 %) ». Or 2 579 fait 15,8 % des
16 266 images, et 30 % des patients. Ce plan suppose donc qu'il s'agit d'**images**, soit environ
1 290 patients diabétiques, dont 330 avec rétinopathie. À vérifier dans le fichier.

### Indépendance

| Contrôle | Constat |
|---|---|
| Pré-entraînement de RETFound-Green | absente : AIROGS, DDR et ODIR-2019 seulement ; l'[article](https://arxiv.org/abs/2405.00117) précise qu'aucune base d'évaluation n'y figure |
| Pré-entraînement de RETFound | absente (MEH-MIDAS et Kaggle EyePACS) |
| Têtes et seuils du projet | jamais utilisée |
| **À déclarer** | les auteurs de Green ont évalué et comparé leur modèle sur BRSET. Le projet a choisi Green après cette publication |

L'écart entre Green et RETFound n'est donc pas remesuré ici : il est déjà publié sur BRSET.

La leçon d'[IDRiD](../../README.md#idrid-doublons) est appliquée : les images presque identiques
(cosinus Green ≥ 0,999) à une image de RFMiD ou d'EyePACS sont **retirées avant toute mesure**, et
leur nombre est publié.

## Population et découpage (fixés avant calcul)

- **Patients diabétiques** d'après le fichier, avec un stade ICDR. C'est la population visée par ce
  dépistage. Les autres patients de BRSET ne sont pas lus par le modèle.
- **Découpage par patient**, 50/50, stratifié par stade maximal, graine 42 : moitié « réglage » et
  moitié « test ». Les deux yeux restent du même côté.
- **Positif** : stade ≥ 1 (« toute rétinopathie »), comme sur les autres bases. « À adresser » :
  stade ≥ 2.
- **Score d'un patient** : moyenne des images de chaque œil, puis maximum des deux yeux (règle déjà
  servie par `--patient-eyes`). Un patient avec un seul œil est gardé et compté.
- Les images de mauvaise qualité sont gardées, comme sur les autres bases.

Précision attendue avec environ 165 patients positifs dans la moitié « test » : pour une
sensibilité de 0,90, IC à 95 % d'environ [0,84 ; 0,94] (Wilson). **S'il y a moins de 100 patients
positifs dans cette moitié, les questions 2 et 3 sont descriptives, sans verdict.**

## Mesures et critères

IC à 95 % par bootstrap sur les patients (1 000 tirages, graine 42), apparié pour les écarts.

### 1. Principal : le dépistage servi, inchangé

Par image, au seuil servi (0,1238), sur tous les diabétiques. C'est la mesure des quatre bases
précédentes.

- **Critère : borne basse de la sensibilité « toute rétinopathie » ≥ 0,80.**
- Rapportés : spécificité, AUROC, sensibilité « à adresser », VPP et VPN.

### 2. Fausses alertes : réglage local, par patient

Trois règles, mesurées sur la moitié « test » :

| Règle | Seuil | D'où il vient |
|---|---|---|
| A, référence | 0,1238, sur l'image au score le plus élevé | servi, EyePACS |
| B | 0,178, sur le score du patient | servi en option, EyePACS |
| **C, locale** | sur le score du patient | moitié « réglage », sensibilité visée 0,90 |

- **Critère, les deux conditions ensemble** : spécificité de C − A, borne basse > 0 ; sensibilité
  de C, borne basse ≥ 0,80.
- **Toujours publié à côté** : fausses alertes et cas ratés **pour 100 examens**, dont les cas « à
  adresser », pour les trois règles.
- C ne change que le point de réglage. Si les fausses alertes baissent parce que plus de malades
  sont ratés, le tableau doit le montrer.

### 3. Calibration : recalage de Platt

Par image, appris sur la moitié « réglage » et mesuré sur la moitié « test », comme sur
[DeepDRiD et Messidor-2](recalibration_site.md).

- **Critère : ECE (15 classes) ≤ 0,05 après recalage, et borne haute de l'écart après − avant < 0.**

### Secondaires, sans verdict

- **Réponse en trois niveaux**, par patient : « pas de signe » sous un seuil bas (sensibilité 0,95
  sur « réglage »), « à adresser » au-dessus d'un seuil haut (spécificité 0,90 sur « réglage »), « à
  revoir par un humain » entre les deux. Publiés ensemble : fausses alertes directes, malades
  classés « pas de signe » et **part à revoir**. Une zone « à revoir » déplace du travail vers un
  lecteur : elle ne compte pas comme une baisse gratuite des fausses alertes. Une première
  [bande autour du seuil](score_de_confiance.md) n'avait pas atteint son critère en rétine ; ici,
  les deux seuils sont choisis sur le site.
- **Adresser à partir du stade 2** : seuil choisi sur « réglage » pour une sensibilité de 0,90 à ce
  stade. Publiés : fausses alertes, et nombre de stades 1 non adressés. Changer la cible du
  dépistage reste une décision médicale.
- **Combien de patients annotés faut-il ?** Seuil C et recalage refaits avec 50, 100, 200 et
  400 patients de « réglage » (200 tirages chacun), avec le nombre de positifs par tirage.
- **D'où viennent les fausses alertes ?** Part des patients sains alertés selon la qualité
  d'image et les autres maladies annotées (drusen, DMLA, œdème maculaire).
- **Par appareil, sexe et tranche d'âge**, au seuil servi et au seuil C. L'âge manque pour un tiers
  de la base.

## Ce que ce plan ne montrera pas

- **« Par centre » veut dire ici « par base »** : trois centres sont réunis et les sources lues ne
  donnent pas de colonne « centre ». L'appareil est le seul découpage possible.
- L'étiquette vient d'un seul lecteur : une partie des « erreurs » peut venir de lui.
- Ce sont des patients de consultation ophtalmologique, pas un dépistage en ville.
- Le stade 4 comprend des yeux déjà traités au laser, sans doute plus faciles à reconnaître.
- Le diabète vient du dossier médical. L'article compte 1 046 images avec rétinopathie, mais 657
  chez les diabétiques déclarés : environ 390 sont donc hors de cette population.
- Un seuil ou un recalage appris sur BRSET ne vaut que pour BRSET.

## Conséquences prévues

| Résultat | Suite |
|---|---|
| 1 atteint | une base externe de plus, sur un nouveau continent ; seuil servi inchangé |
| 1 non atteint | limite écrite dans le README, la fiche du modèle et la note J90 |
| 2 atteint | règle C ajoutée à la [procédure d'adaptation](../ADAPTATION_SITE.md) ; aucun seuil brésilien servi par défaut |
| 2 non atteint | le réglage local ne suffit pas ; les fausses alertes viennent alors surtout du classement, ce qui demanderait une autre tête et un autre plan |
| 3 atteint ou non | ligne ajoutée au bilan par base ; le score n'est jamais présenté comme une probabilité sans recalage local |

Les résultats sont publiés dans tous les cas. Après lecture, **aucun autre réglage sur BRSET**.
mBRSET (même équipe, appareil portable sur téléphone) n'est pas ouverte : elle reste disponible pour
une confirmation future, avec son propre plan.

## Accès et protection des données

1. Marc suit la formation CITI « Data or Specimens Only Research », demande l'accréditation
   PhysioNet (une personne de référence est demandée), puis signe l'accord d'utilisation. La
   demande décrit l'usage réel, machine comprise.
2. **Calcul sur le PC du projet seulement** : ni Kaggle, ni Colab, ni autre service en ligne.
3. **Aucune image, étiquette ni ligne par patient n'est transmise à un tiers, assistant IA
   compris.** Les scripts n'affichent et n'écrivent que des totaux.
4. Images, embeddings et scores restent hors du dépôt. Aucun effectif de moins de 10 patients n'est
   publié.
5. Licence PhysioNet Credentialed Health Data 1.5.0 : recherche seulement. Son texte est relu avant
   signature, puis ajouté à [DROITS_DONNEES.md](../DROITS_DONNEES.md).

## Exécution

1. Validation de ce plan (faite le 17 décembre 2026).
2. Script `scripts/brset.py` et tests sur données synthétiques, commités **avant** l'ouverture des
   étiquettes.
3. Après l'accès, contrôle de la structure : colonnes, effectifs par stade, yeux par patient. Seule
   la lecture du fichier peut alors être adaptée. Tout autre changement est daté ici avant calcul.
4. Passage unique. Le rapport `results/brset.json` n'est jamais réécrit.

Calcul estimé à 25 minutes sur le PC pour environ 2 600 images (0,5 s par image).

**Calendrier proposé** : si l'accès n'est pas obtenu au 15 janvier 2027, le passage se fera après
J90. La note J90 (30 janvier) ne dépend pas de ce plan.

## Ajouts datés

**18 décembre 2026, avant tout accès aux données BRSET** (audit du script sur données fictives) :

- **Annotations manquantes.** Une case vide de qualité ou de maladie annexe n'est plus lue comme
  « non ». Par patient : le défaut est présent si une photo le montre, absent si toutes les photos
  sont annotées sans lui, inconnu sinon. La part de patients sains alertés est publiée « avec »,
  « sans » (absences explicites seulement) et « inconnu ».
- **Patients annotés nécessaires.** Pour chaque effectif : nombre de tirages retenus, nombre de
  tirages exclus (aucun positif, ou une seule classe d'images), et nombre de positifs par tirage
  résumé par minimum, quartiles, médiane et maximum. Les valeurs de chaque tirage ne sont pas publiées.
- **Petits effectifs.** Dans une répartition dont le total est publié, une case « <10 » seule
  entraîne le masquage d'une deuxième case (« masqué »).

**18 décembre 2026, second ajout, toujours avant tout accès aux données** (nouvel audit) : dans un
sous-groupe, si le total, les positifs ou leur différence (les négatifs) vaut de 1 à 9, les deux
nombres publiés sont masqués ; les quantiles de positifs par tirage inférieurs à 10 sont remplacés
par « <10 ».

**22 décembre 2026, toujours avant tout accès aux données** : si la règle de l'étape 1 du
[plan « tête plus riche »](tete_riche.md) est remplie, la tête B1, figée par l'empreinte de ses
poids et son seuil, est évaluée une seule fois sur les mêmes patients que la tête servie, avec le
critère de ce plan (spécificité à sensibilité 0,90, B1 − tête servie ≥ +0,10 et borne basse > 0 ;
borne basse de la sensibilité ≥ 0,80 au seuil de B1). Rien d'autre ne change dans ce plan.

**23 décembre 2026, toujours avant tout accès aux données** : si la règle de l'étape 1 du
[plan d'adaptation de RETFound-Green](adaptation_green.md) est remplie, G (figé par l'empreinte de
ses poids et son seuil) et K1 (empreinte `3ba3997dfb046538`) sont évalués une seule fois sur les
mêmes patients que la tête servie, moitié « test », par patient. Critères : spécificité à
sensibilité 0,90, G − tête servie ≥ +0,10 et borne basse > 0 ; AUROC G − K1, borne basse > 0 ;
borne basse de la sensibilité ≥ 0,80 au seuil de G. Rien d'autre ne change dans ce plan.

**23 décembre 2026, après-midi** : on a décidé de ne pas demander l'accès à BRSET (coût) ; aucune
donnée n'a été ouverte. La preuve du [plan d'adaptation de RETFound-Green](adaptation_green.md)
se fait sur MMRDR (ajout daté du même jour). Ce plan reste en l'état, sans exécution prévue.
