# Prédiction et explicabilité

`predict.py` sur une image nouvelle, puis Grad-CAM et contrôle par occlusion. Retour au [guide](../GUIDE.md).

## Prédire sur une image nouvelle

```bash
python predict.py image1.jpg image2.png --head heads/odir_crop-mask_head.pt \
    --checkpoint third_party/retfound/checkpoints/RETFound_mae_natureCFP.pth \
    --thresholds results/decision_odir.json --policy f1 --out predictions.json
```

`--out` écrit `{"schema", "provenance", "predictions"}`, schéma
`visual-health/predictions-v3`. La provenance donne la tête, le checkpoint et le fichier de seuils
avec leurs empreintes, la politique, la préparation des images, le routeur et le commit ; chaque
prédiction porte l'empreinte du contenu de son image (`image_sha256`). Deux runs sur des chaînes
différentes, ou une image remplacée au même chemin, se distinguent ainsi sur l'export seul.

- **Empreintes de la tête** : `head_file_sha256`, empreinte du fichier (16 premiers caractères
  hexadécimaux du SHA-256, comme toutes les empreintes `*_sha256` de fichiers) ; `head_sha256`,
  empreinte des poids (SHA-256 complet), celle à laquelle les seuils sont liés.
- **Routeur** (`--modality-check`) : `router_head_sha256`, `router_checkpoint_sha256` (checkpoint
  DINOv2 effectivement lu) et `router_checkpoint_check` : « fait », « non demandé », ou
  « impossible » avec la raison.
- **Lire un ancien export** : selon `schema`. En `predictions-v2` (23 nov. au 17 déc.),
  `head_sha256` désignait l'empreinte du **fichier** de la tête, et les champs du routeur ci-dessus
  n'existaient pas.

**Lire un résultat** (7 décembre, audit P1). Le champ `probability` est le **score du
modèle** : il n'est pas calibré sur votre site et ce n'est pas un risque individuel
(`score_note` dans le JSON, rappelé à l'écran et dans la démo). Chaque prédiction porte un
`status` : « qualité insuffisante : image refusée, aucun score », « type d'image non pris en
charge selon le routeur », « à revoir » (zone proche du seuil), « scores seuls, sans
décision » ou « analysée ». Un refus ou une absence de décision n'est jamais un négatif.
Le champ `status` a été ajouté le 7 décembre, sans changer le schéma de l'époque (v2).

**Choisir le modèle** : la tête indique le sien. RETFound est l'exemple
ci-dessus ; pour RETFound-Green (tête RFMiD uniquement) :

```bash
python scripts/train_green_head.py --rfmid-root data/raw/rfmid --embeddings embeddings \
    --checkpoint third_party/retfound_green/retfoundgreen_statedict.pth
python scripts/decision_metrics.py --dataset rfmid --variant green --head heads/rfmid_green_head.pt \
    --embeddings embeddings --out results/decision_rfmid_green.json
python predict.py image1.jpg --head heads/rfmid_green_head.pt \
    --checkpoint third_party/retfound_green/retfoundgreen_statedict.pth \
    --thresholds results/decision_rfmid_green.json
```

Dépistage RD servi par `--dr-screening` depuis le 29 décembre : le réseau classique K1 (ConvNeXt-Tiny réentraîné sur RFMiD + EyePACS). Son
corps est `third_party/k1/k1_convnext_tiny.pt` (hors dépôt, empreinte `3ba3997dfb046538`), sa
dernière couche `heads/dr_screening_k1_head.pt`, son seuil `results/decision_dr_screening_k1.json`
(sensibilité 0,90 sur la validation EyePACS, 0,0452). `save_k1_head.py` vérifie que corps puis tête
redonnent exactement la sortie de K1 ; le Predictor servi redonne ses scores publiés sur cinq bases
(écart ≤ 1,2·10⁻⁷, vérifié le 27 décembre). C'est le seuil recommandé ; sa charge de relecture se vérifie sur chaque site : au Paraguay, il
repère plus de cas que le dépistage précédent, au prix de plus de fausses alertes.

```bash
python scripts/save_k1_head.py --checkpoint third_party/k1/k1_convnext_tiny.pt
python predict.py image1.jpg --dr-screening
```

Dépistage précédent (tête Green RFMiD + EyePACS), disponible par `--head` ; son script vérifie
qu'elle redonne exactement le seuil et les mesures sur DDR de `results/dr_screening_sensitivity.json` :

```bash
python scripts/save_dr_screening_head.py --rfmid-root data/raw/rfmid --embeddings embeddings \
    --checkpoint third_party/retfound_green/retfoundgreen_statedict.pth
python predict.py image1.jpg --head heads/dr_screening_green_head.pt \
    --checkpoint third_party/retfound_green/retfoundgreen_statedict.pth \
    --thresholds results/decision_dr_screening.json --policy sensitivity
```

**Toute rétinopathie par patient**, en option. Utiliser uniquement des photos distinctes du même
patient, avec un côté par image. La règle B retient la moyenne par œil, puis le maximum des deux.
Pour K1, seuil 0,06418 ([mesure](../../results/dr_screening_patient_k1.json)). Sensibilité observée
de 0,985 sur DeepDRiD et 0,931 sur Messidor-2, spécificité de 0,319 et 0,412. Ces bases ont déjà
servi. Les chiffres 0,917 et 0,813 de sensibilité concernent l’ancien modèle V.

Dans `patient_decision`, lire `criterion` et `decision`. L’ancien champ `refer` indique la positivité
du dépistage de **toute** rétinopathie. Il ne prescrit aucune orientation. Les images refusées ou
inutilisables sont écartées. Si un œil manque, si le routeur est absent ou si une image signalée
contribue au calcul, la décision est suspendue (`null`). Un doublon de contenu est refusé.
Le seuil par patient est indépendant du seuil par image du site.

```bash
python predict.py og1.jpg og2.jpg od1.jpg od2.jpg --dr-screening --patient-eyes G G D D
```

Peau (aide en dermoscopie, 8 classes ISIC 2019 ; contrôle de flou propre à la peau,
calibré par `scripts/calibrate_skin_quality.py`). Tête servie depuis le 20 novembre :
PanDerm-Large appris sur ISIC 2019 (« P »), seuil « sensibilité » de la validation ISIC
2019, enregistrée et vérifiée par `scripts/save_panderm_skin_head.py` ; poids PanDerm
dans `third_party/panderm/panderm_large.pth`. L'ancienne tête DINOv2-B
(`heads/isic2019_dinov2b_head.pt`) reste utilisable avec `--head` et `--dermoscopie`. Le routeur, actif par défaut,
avertit si l'image ne ressemble pas au type de la tête (`--no-modality-check` pour le
désactiver) :

```bash
python predict.py lesion.jpg --skin --dermoscopie
```

`--dermoscopie` est obligatoire avec `--skin` depuis le 2 décembre, et avec toute tête peau
chargée par `--head` depuis le 15 : il déclare que l'image a
été prise avec un dermatoscope (seul type d'image validé) ; sans lui, la prédiction est
refusée avec un message ([plan](../plans/declaration_dermoscopie.md)).

Glaucome (7 décembre, démonstration locale) :

```bash
python scripts/save_glaucoma_head.py --odir-images "data/raw/odir/ODIR-5K/ODIR-5K/Training Images"
python predict.py mon_fond_d_oeil.jpg --glaucoma --trust-checkpoint
```

La tête glaucome (RETFound, apprise sur AIROGS, [plan et résultat](../plans/glaucome.md)) n'est
pas distribuée (clause « pas de modification » d'AIROGS) : le premier script la met au format
servi sur le poste qui possède la tête du 27 novembre, sans la réentraîner, et vérifie que
`predict.py` redonne le score de la mesure. Validée sur ODIR (AUROC 0,849), mais le seuil ne se
transpose pas à PAPILA (sensibilité 0,29) : il doit être vérifié sur les images du site. Sur un
autre site, HYGD, la tête classe moins bien (AUROC 0,764, critère non atteint), et encore moins bien sur
Chákṣu (Inde, appareils portables surtout : AUROC 0,650, sensibilité 0,24 au seuil gelé).

Zone « à revoir » (option accordée le 26 novembre, désactivée par défaut, avec `--skin`
seulement) : si le score du mélanome est proche du seuil (distance en logit inférieure à
0,2524, largeur qui place 10 % de la validation ISIC 2019 dans la zone), un avertissement
s'ajoute : « Relecture nécessaire : le score de mélanome est proche du seuil utilisé pour le
signaler. » La décision affichée ne change pas. Sur MILK10k,
6,4 % des lésions sont signalées ; hors de cette zone, sensibilité 0,829 contre 0,802 et
spécificité 0,863 contre 0,843 (`results/confidence_band.json`). Avec `--out`, le détail est
ajouté sous `review_band` pour chaque image. La zone n'a pas été retenue pour la
rétinopathie (critère non atteint).

```bash
python predict.py lesion.jpg --skin --dermoscopie --review-band
```

Localisation (`--explain DOSSIER`, 20 novembre) : pour chaque maladie positive (trois au
plus, `--explain-max`), une planche PNG montre l'image et, à droite, en cyan, au plus 5 %
des pixels, ceux dont le masquage fait le plus baisser le score (carte d'occlusion, carré
de 1/7 de l'image ; moins si peu de pixels ont un effet positif, aucun s'il n'y en a pas).
Chaque planche porte le nom de l'image, son extension et une empreinte de son chemin : deux
images de même nom ne s'écrasent pas ; le JSON donne aussi la part de l'effet hors de la rétine (un fort pourcentage
signale un raccourci possible). Environ 20 s par carte avec Green sur ce PC (processeur).
Ce n'est pas une segmentation : sur IDRiD, les cartes de Green suivent les lésions mieux que
leur seule position, mais l'accord reste modeste (AUROC au pixel 0,66). Sur DDR, second
centre (4 décembre), le résultat se retrouve : AUROC 0,67, écart à la position +0,12
[+0,11 ; +0,14] ; mesure non aveugle, car DDR est dans le pré-entraînement de Green
([plan et résultat](../plans/occlusion_externe.md)). Rien n'est mesuré pour les autres
maladies ni pour la peau. `predict.py` redonne les cartes de cette mesure
(écart ≤ 2×10⁻⁵ sur les 3 images disponibles sur ce PC,
[contrôle](../../results/predict_check_explain.json)).

Seconde planche (4 décembre, RETFound-Green et fond d'œil seulement, une par image) : en
cyan, les 5 % de pixels à la plus forte probabilité de lésion de rétinopathie, d'après une
segmentation par case apprise sur les 54 images d'apprentissage d'IDRiD
(`heads/lesions_green_cells.pt`, construit par `scripts/build_lesion_model.py`). Mesurée en
passage unique contre l'union des lésions : AUROC au pixel 0,859 sur IDRiD test (aveugle)
et 0,855 sur DDR (non aveugle), contre 0,657 et 0,673 pour l'occlusion ; écart apparié
+0,20 [+0,17 ; +0,24] et +0,18 [+0,17 ; +0,19] ([plan et résultat](../plans/cartes_explain.md)).
Elle montre où sont probablement les lésions, pas ce qui fait monter le score ; probabilité
non calibrée (`max_probability` dans le JSON). Elle met toujours 5 % de l'image en cyan, même
sur un fond d'œil sain : une image sans rétinopathie sur deux a au moins une case à 0,5 ou plus
(Messidor-2, [résultat du 9 décembre](../plans/carte_lesions_images_saines.md)). Elle ne dit donc
pas si l'image contient des lésions ; elle localise sur une image déjà jugée malade.

Depuis le 10 décembre, la planche servie est la **v2** (`heads/lesions_green_cells_v2.pt`,
[plan et résultat](../plans/carte_lesions_v2.md)) : même méthode, apprise aussi sur 134 rétines
saines d'IDRiD. Une case n'est colorée que si sa probabilité atteint le plancher 0,4725 et si
la tête de dépistage est positive ; sinon la planche droite reste assombrie (`floor`,
`coloured_cells` et `shown` dans le JSON). Test unique du 9 décembre : détection sur DeepDRiD
0,894 [0,874 ; 0,912] ; localisation sur TJDR 0,821 contre 0,835 pour la v1, écart −0,014
[−0,023 ; −0,005], limite de −0,02 manquée de 0,003 : servie après accord, la perte
étant très faible. Le plancher ne se transpose pas d'un centre à l'autre : sur DeepDRiD, avec
cet affichage, 26 % des images saines ont encore au moins une case colorée (90 % des
rétinopathies modérées ou plus). Sur FDR26 (Maroc), aucune case n'est colorée sur 31 % des
rétinopathies modérées ou plus : **une planche sans couleur ne veut pas dire que l'œil est sain**
([résultat du 11 décembre](../plans/carte_lesions_v1_v2_fdr26.md)), et `predict.py` le rappelle. Quelques secondes de plus par image. Avec K1
(`--dr-screening`), la carte est calculée par RETFound-Green, chargé à part sur la même image, et ne
se colore que si K1 est positif ; ses mesures ci-dessus ont été faites avec la tête Green. Avec une
autre tête (RETFound, peau), elle n'est pas produite et un message le dit.

```bash
python predict.py mon_fond_d_oeil.jpg --dr-screening --explain cartes/
```

Même chaîne que l'entraînement (`src/pipeline/inference.py`, testé pour
redonner exactement les probabilités de `run_baseline.py` ; Green : écart
≤ 6×10⁻⁶ sur 20 images avec les vrais poids,
[contrôle](../../results/predict_check_rfmid_green.json)) : contrôle qualité sur
le fichier d'origine, prétraitement et taille d'image lus dans la tête, modèle
figé, tête, puis décision par maladie.

- `--thresholds` : seuils choisis sur la validation par
  `scripts/decision_metrics.py`. `--policy f1` : compromis entre maladies
  ratées et fausses alertes ; `--policy sensitivity` : dépistage
  (sensibilité ≥ 0,90 visée), beaucoup plus de fausses alertes. Sans
  fichier de seuils : scores seuls. Les seuils publiés valent pour
  les têtes du run publié (crop-mask, 30 epochs, graine 42).
- Maladies en preuve insuffisante (moins de 10 cas) : probabilité sans
  décision.
- `--reject-unusable` : une image qui échoue au contrôle qualité n'est pas
  passée dans le modèle (par défaut, les scores techniques restent visibles sans verdict).
- `--quality-warning` (fonds d'œil) demande deux fichiers locaux, non
  versionnés : le checkpoint DINOv2-B (`--quality-checkpoint`) et le
  détecteur `results/quality_deepdrid_detector.npz`. Ce dernier contient aussi des
  scores par image, d'où son absence du dépôt ; il est fourni par l'auteur du projet.
  Les deux empreintes sont vérifiées au chargement (détecteur `950776ad28b4342c`,
  checkpoint `ba7954cb2db99604`) ; sans le fichier, l'option s'arrête avec un message
  explicite et le test d'empreinte locale est sauté.
- Image non lue (absente, illisible, ou en niveaux de gris à plus de 8 bits) : signalée avec sa
  raison (`error` dans le JSON), sans score ; les autres images du lot sont analysées et le code
  de sortie vaut 1.
- Les seuils sont **liés à la tête** : `scripts/decision_metrics.py --head
  <tête> --embeddings embeddings` enregistre l'identité exacte de ses poids et ce
  qu'elle suppose (modèle, prétraitement, taille, classes), après avoir vérifié
  qu'elle redonne les prédictions de validation et de test (`--head` seul est
  refusé). `predict.py` refuse ensuite les seuils d'une autre tête, même
  réentraînée à l'identique, et tout seuil hors de [0, 1]. Un ancien fichier sans
  identité n'est accepté qu'avec `--allow-unverified-thresholds`, signalé comme
  non vérifié.
- Refus si la tête a été entraînée avec un autre checkpoint ou une autre
  version du prétraitement (têtes récentes ; les anciennes sont acceptées
  avec un avertissement).

Outil de recherche, non validé cliniquement : les décisions ne sont pas un
diagnostic.

### Repère exploratoire de grade ≥ 2

Repère exploratoire de grade ≥ 2 **par image** pour K1. Le champ `DR.referable` expose
`nominal_threshold` (0,12929 sur EyePACS), `threshold` (maximum du nominal et du seuil de
toute rétinopathie appliqué), la source et le résultat « seuil atteint » ou « seuil non atteint ».
Les [résultats au seuil nominal](../plans/k1_a_adresser.md) ne se généralisent pas à un autre seuil.
Un type incompatible ou une qualité insuffisante suspend les décisions et les cartes.
En mode technique explicite `--no-modality-check`, la console conserve les calculs par image,
sans repère de grade ≥ 2 ni décision patient. La démo exige un routeur pour ces deux fonctions.

### Probabilité et seuil recalés sur un site

**Seuil recommandé : le seuil fixé d'avance de K1 (0,0452).** Il est réglé pour manquer le moins de cas possible, au prix de fausses alertes (décision du 30 décembre 2026). Un seuil
recalé sur le site n'est pas recommandé : il réduit les fausses alertes en manquant plus de cas. Le
recalage de la probabilité seule ne change aucune décision.

Définir `SITE` comme chemin absolu vers un dossier protégé **hors du dépôt**. Les exemples utilisent
Bash. Utiliser le même appareil, la même tête et les mêmes règles d’inclusion dans les deux lots.
Conserver un identifiant pseudonyme stable entre lots. Le CSV contient `image_sha256` (empreinte
de l’export) ou `image`, puis `patient` et `dr` (0 ou 1). Vérifier le bilan des lignes non appariées.

```bash
python predict.py --dr-screening "$SITE"/reglage/*.jpg --out "$SITE/reglage.json"
python scripts/recaler_site.py --predictions "$SITE/reglage.json" --labels "$SITE/reglage.csv" \
  --site "Centre X, appareil Y" --out "$SITE/candidat.json"
```

Dès 50 patients appariés, le script estime un recalage de probabilité. Avec 100 images ou plus, il
propose un seuil visant une sensibilité apparente de 0,90, sauf avec `--sans-seuil`.
Ces minima techniques ne prouvent pas la précision du résultat. Le fichier candidat ne modifie
aucune décision. Ne pas interpréter la valeur recalée comme un risque individuel.

Avant de consulter le second lot, fixer le minimum de patients par classe dans chaque lot
(`MIN_PATIENTS_CLASSE`), la sensibilité minimale et le taux maximal de fausses alertes parmi
toutes les images évaluables, en fractions de 0 à 1. Les objectifs relèvent du protocole du site.
Deux patients par classe constituent le plancher logiciel, sans valeur de recommandation médicale.

```bash
python predict.py --dr-screening "$SITE"/validation/*.jpg --out "$SITE/validation.json"
python scripts/recaler_site.py --predictions "$SITE/reglage.json" --labels "$SITE/reglage.csv" \
  --site "Centre X, appareil Y" --out "$SITE/actif.json" \
  --validation-predictions "$SITE/validation.json" --validation-labels "$SITE/validation.csv" \
  --min-par-classe "$MIN_PATIENTS_CLASSE" --sensibilite-min "$SENS_MIN" --fausses-alertes-max "$FA_MAX"
python predict.py --dr-screening --site-calibration "$SITE/actif.json" "$SITE"/nouvelles/*.jpg
```

L’activation exige un appariement complet des deux lots, y compris les refus, sans patient
ni contenu commun et avec les contrôles de modalité et de qualité. Corriger les erreurs de lecture
avant activation et conserver le bilan des exclusions. Les taux portent sur les images évaluables.
Le champ `bootstrap_ci95` rééchantillonne les patients entiers 1 000 fois. Il précise le nombre
de tirages avec les deux classes. Les intervalles sont descriptifs, les objectifs logiciels
s’appliquent aux estimations ponctuelles. Aucun ajustement après lecture du lot réservé. Conserver les intervalles
et l’analyse des refus dans le dossier du pilote. En cas d’échec, le fichier actif reste intact.
En cas de remplacement, l’ancienne version est conservée sous `actif.json.previous`. Relancer avec
ce chemin pour revenir à la version précédente, ou sans `--site-calibration` pour retrouver le
seuil du modèle. La version v1 reste lisible pour la probabilité seule. Refaire le recalage pour
les fichiers v2 expérimentaux. La v3 consigne les objectifs et le bilan de validation.

## Démo locale dans le navigateur

```bash
python demo.py                 # depuis la racine du dépôt, puis ouvrir http://127.0.0.1:8765
vh-demo --root <dépôt>         # après pip install -e . (ou une wheel), depuis n'importe où
```

Avant une présentation, ajouter `--precharger` : les modèles et le routeur sont chargés avant
l'ouverture de la page (durées affichées), et la première analyse ne paie plus le chargement des poids.

**Sur un téléphone Android** : la page refuse toute adresse autre que `127.0.0.1` ou
`localhost`, donc le Wi-Fi local ne marche pas (voir [SECURITY.md](../../SECURITY.md)). Relier le
téléphone en USB (débogage USB activé), lancer `adb reverse tcp:8765 tcp:8765` sur le PC, puis
ouvrir `http://127.0.0.1:8765` dans le navigateur du téléphone. Le calcul reste sur le PC.

Une page pour déposer une image et choisir l'usage : dépistage de la rétinopathie
diabétique, peau en dermoscopie et, si ses fichiers locaux sont sur le poste, glaucome (les entrées du registre `src/pipeline/registry.py` qui
ont une option dans `predict.py`). Même calcul que `predict.py --dr-screening`, `--skin` ou `--glaucoma` :
contrôle qualité, routeur de modalité, seuils « sensibilité » et avertissements ; contrôlé
le 24 nov. sur une image ISIC 2019 (probabilités identiques à `predict.py`). La page n'écoute
que sur la machine locale ; l'image est écrite dans un fichier temporaire puis supprimée
après l'analyse. Premier passage plus lent (13 à 37 s selon l'usage, chargement des poids), puis
environ 2 s de calcul par image sur ce PC, et 4 à 7 s de l'envoi à l'affichage dans la page ([mesures](installation.md#poste-mesuré--temps-et-mémoire)). Deux cases facultatives
(11 déc.) ajoutent les cartes de `predict.py --explain` : les zones suspectes de la rétine
(quelques secondes) et la carte d'occlusion (environ une minute). Avec
`--site-calibration "$SITE/actif.json"` (voir plus haut), la page affiche aussi la probabilité
recalée sur le site pour le dépistage, et décide au seuil du site s'il en a un ; le fichier est vérifié au démarrage
contre la tête du dépistage. Pour le dépistage, la page propose aussi la décision par patient
(22 déc.) : on indique l'œil de chaque image analysée, puis « Décision pour le patient »
applique la règle B de `predict.py --patient-eyes` (moyenne de chaque œil, maximum des deux,
seuil par patient), avec les mêmes avertissements ; « Nouveau patient » vide la liste. Changer d’usage
efface également le dossier et les contrôles sélectionnés. Une réponse encore en attente sera
ignorée. « Ignorer cette analyse » arrête aussi le calcul sur le poste (29 déc.) : une analyse en
attente n'est pas calculée, une analyse en cours s'arrête avant l'étape suivante ou, pendant la carte
d'occlusion, avant le lot d'images suivant (essai sur ce PC : arrêt 0,4 s après la demande). Le choix de l’œil est réservé au dépistage avec règle patient disponible. Pour la
peau, la déclaration de dermoscopie est obligatoire.

Le paquet contient le code et la page (`src/pipeline/demo_page.html`), pas les têtes, les
seuils ni les poids : la démo les lit sous `--root` (par défaut le dossier courant, comme
`predict.py`) et ne présente que les usages installés. Sans usage complet, elle indique les fichiers manquants. La CI construit la wheel,
l'installe dans un environnement neuf hors du dépôt et vérifie que la page répond.

## Explicabilité (Grad-CAM)

```bash
python scripts/gradcam_examples.py --dataset rfmid --data-root <chemin RFMiD> \
    --checkpoint third_party/retfound/checkpoints/RETFound_mae_natureCFP.pth \
    --head heads/rfmid_head.pt --out results/gradcam_rfmid.png
```

Pour les classes les mieux reconnues (ou `--classes`), prend les vrais
positifs de validation les plus sûrs et les montre à côté de leur carte
Grad-CAM. À relire : la chaleur doit tomber sur des structures plausibles
(lésions, disque optique, macula), pas sur un artefact (bords, fond noir,
texte).

Deux pièges propres aux ViT, gérés dans `src/explainability/gradcam.py` :
- un bloc de transformer sort une séquence de tokens, pas une carte 2D :
  `reshape_transform` retire le token CLS et replie les 196 patches en grille
  14×14 ;
- le backbone est gelé : sans entrée dérivable, aucune activation ne porte de
  gradient et Grad-CAM échoue. L'entrée est donc rendue dérivable.

### Contrôle par occlusion

Sur RETFound, Grad-CAM s'allume surtout sur le fond noir et les bords
(planches de `results/`) : tokens « artefacts » de forte norme des ViT MAE,
ou vrai raccourci (forme du masque, caméra) ? L'occlusion tranche sans passer
par les gradients :

```bash
python scripts/occlusion_examples.py --dataset rfmid --data-root <chemin RFMiD> \
    --checkpoint third_party/retfound/checkpoints/RETFound_mae_natureCFP.pth \
    --head heads/rfmid_head.pt --out results/occlusion_rfmid.png --json results/occlusion_rfmid.json
```

Mêmes classes et mêmes images que la planche Grad-CAM. Un carré gris de
32 px glisse sur l'image (pas de 16 px) ; la carte montre la chute du
**logit** de la classe quand chaque zone est cachée (le logit, car à p = 1,00
la probabilité est saturée). Gris = moyenne ImageNet, pas noir : du noir sur
le fond noir ne changerait rien et masquerait un raccourci sur la forme du
masque. Deux mesures par image :

- `fond gris` (`fond Δ` sur les anciennes planches) : variation du logit quand tout le hors-champ (marges noires ou
  blanches) est remplacé par du gris. Proche de 0 : le fond ne compte pas.
  Fortement négatif : raccourci.
- `hors champ a/b` : part de l'effet d'occlusion hors rétine (a) contre part
  de l'image hors rétine (b). a nettement au-dessus de b : le modèle
  s'appuie sur le fond plus que sa surface ne l'explique.

Ces planches portent sur 3 images par classe choisies parmi les mieux
prédites. Pour un contrôle sur la population :
`scripts/occlusion_population.py` tire des malades et des sains au hasard
(graine fixe), passe les mêmes images dans plusieurs têtes et donne la
différence appariée ; `notebooks/kaggle_gpu_checks.ipynb` le lance sur ODIR
(`none` contre `crop-mask`, ~45 min sur T4).

Si l'occlusion tombe sur les lésions alors que Grad-CAM tombe sur le fond,
c'est Grad-CAM qui se trompe sur ce modèle, pas le modèle.
