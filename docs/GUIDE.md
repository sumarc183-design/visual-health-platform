# Guide d'utilisation

Détail de tout ce que le [README](../README.md) résume : installation, données,
exécution, explicabilité, tests et points d'attention techniques.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt   # dépendances + pytest + ruff
pre-commit install                    # optionnel : lint et format à chaque commit
pip install -e . --no-deps            # optionnel : commandes vh-predict et vh-baseline, import de src/ partout
```

Poste de travail actuel : Windows 11 sans GPU NVIDIA, voir
[Installation sous Windows 11](#installation-sous-windows-11-sans-gpu-nvidia) ; les
commandes de ce guide sont écrites pour Bash (Git Bash sous Windows, Linux, macOS).

Python 3.10 ou plus. `requirements.txt` borne chaque dépendance à la version
majeure validée (Windows 11, Kaggle et Colab ; Mac Intel jusqu'au 16 novembre 2026).

Index des scripts par thème (données, rétine, peau, qualité, routeur, localisation) :
[scripts/README.md](../scripts/README.md).

## Poids RETFound

Dépôt HuggingFace protégé (« gated ») : créer un compte, accepter les
conditions sur la page du modèle
([RETFound_mae_natureCFP](https://huggingface.co/YukunZhou/RETFound_mae_natureCFP)),
puis créer un token en lecture.

```bash
hf auth login   # colle le token quand il est demandé (pas dans l'historique du shell)
python scripts/download_retfound_checkpoint.py \
    --repo-id YukunZhou/RETFound_mae_natureCFP \
    --out third_party/retfound/checkpoints
```

Le fichier fait ~3,7 Go (il contient aussi le décodeur MAE, ignoré au
chargement). Une erreur 401/403 vient du token ou des conditions non
acceptées. Seules les variantes MAE (ViT-L/16) sont compatibles ; les
variantes DINOv2 (ViT-L/14) ne le sont pas.

**Licence** : RETFound est en **CC BY-NC 4.0** — recherche et usage non
commercial uniquement. Voir [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Données

RFMiD et ODIR se téléchargent depuis Kaggle sans compte :

```bash
pip install kagglehub
python -c "import kagglehub; print(kagglehub.dataset_download('andrewmvd/retinal-disease-classification'))"
python -c "import kagglehub; print(kagglehub.dataset_download('andrewmvd/ocular-disease-recognition-odir5k'))"
```

Les chemins affichés ont directement la structure attendue par les loaders.
`python scripts/download_rfmid_odir.py --out data/raw` fait la même chose et
les relie dans `data/raw/{rfmid,odir}/` (lien symbolique, `--copy` pour
copier ; `--rfmid-from`/`--odir-from` pour une archive extraite à la main,
copiée sans toucher la source). `scripts/download_isic.py` prépare la phase 2
(dermatologie).

### RFMiD

CSV à 45 colonnes de pathologies + `Disease_Risk` (label binaire à part). Le
sous-ensemble de 28 classes est dérivé du train (classes avec au moins 5
positifs), jamais recalculé sur la validation ou le test, pour éviter la fuite.

### ODIR-5K

Chaque ligne de `full_df.csv` est l'image d'**un** œil, mais les colonnes
`N/D/G/C/A/H/M/O` sont le diagnostic du **patient** (les deux yeux). Les
recopier sur l'image étiquette faux 20,8 % des images (un œil sain de patient
diabétique devient « D » ; 45 % des « O » sont faux).

Par défaut (`--odir-labels eye`), l'étiquette est reconstruite pour l'œil
photographié depuis ses propres mots-clés diagnostiques. Validation : le OU
des deux yeux redonne exactement le diagnostic patient pour 3 358 / 3 358
patients. `--odir-labels patient` reproduit l'ancien protocole.

Le split est **groupé par patient** (les deux yeux d'un patient restent du
même côté) : 70 % train, 15 % validation, 15 % test. La validation est
identique au split d'origine 85/15, sur lequel les premières décisions ont
été prises (étiquettes par œil, prétraitement) ; le test est donc tiré dans
l'ancien train, jamais évalué. Toutes les décisions se prennent sur la
validation, le test n'est lu qu'une fois à la fin. `--odir-test-fraction 0`
redonne le split d'origine sans test (premiers résultats publiés).
`Testing Images/` n'a pas de label (test caché du challenge d'origine) et
n'est pas utilisé.

## Lancer la baseline

```bash
python run_baseline.py --dataset rfmid --data-root <chemin RFMiD> \
    --checkpoint third_party/retfound/checkpoints/RETFound_mae_natureCFP.pth \
    --epochs 30 --save-head heads/rfmid_head.pt --results-json results/rfmid.json
```

Enchaîne contrôle qualité → embeddings RETFound figés (images 224×224
normalisées ImageNet) → tête linéaire multi-label → AUROC macro et par
classe avec IC à 95 %, F1 macro (seuil 0,5), et gap train − validation.
`--seed` fixe l'entraînement de la tête. `--eval-split test` évalue sur le
test (officiel pour RFMiD, 15 % des patients pour ODIR), à lancer une seule
fois, réglages figés sur la validation. Sans `--data-root` : images
synthétiques ; sans `--checkpoint` : poids aléatoires (plomberie uniquement,
signalé en sortie).

Options utiles :

- `--embeddings-cache <dossier>` : le backbone est figé, l'embedding d'une
  image ne dépend que de l'image, du prétraitement, de la taille et du
  checkpoint. Le cache (un `.npz` par combinaison, indexé par image) évite de
  refaire ~10 min de GPU à chaque run ; si tout est en cache, le backbone
  n'est même pas chargé et le run tourne sur CPU en quelques secondes.
  Chaque cache enregistre une empreinte de sa configuration (contenu du
  checkpoint, prétraitement et sa version `PREPROCESS_VERSION`, taille
  d'image) et refuse d'être réutilisé avec une autre : supprimer le fichier
  pour recalculer. Un ancien cache sans empreinte est adopté une fois, avec
  un avertissement ; si le checkpoint est absent de la machine (tête seule
  sur CPU), son empreinte n'est pas vérifiée.
- `--epochs` (défaut 30) et `--head-batch-size` (défaut 16) : réglages de la
  tête des résultats publiés. `--batch-size` ne règle que l'extraction des
  embeddings.
- `--trust-checkpoint` : les poids sont chargés avec
  `torch.load(weights_only=True)`. Si le fichier contient d'autres objets, le
  chargement complet (pickle, qui peut exécuter du code) n'est accepté que
  pour un fichier de `third_party/retfound/checkpoints/` (téléchargé par
  `scripts/download_retfound_checkpoint.py`) ou avec cette option.
- `--predictions <fichier.npz>` : probabilités image par image du jeu évalué,
  avec les étiquettes et les patients. De quoi calculer IC, comparaisons,
  seuils par classe ou calibration sans relancer le GPU.
- `--bootstrap N` (défaut 1000) : IC à 95 % par bootstrap **sur les
  patients** pour ODIR (les deux yeux d'un patient sont corrélés ; les tirer
  image par image rétrécirait les intervalles) ; **par image** pour RFMiD,
  qui ne fournit pas d'identifiant patient. Classes à moins de 10 positifs
  signalées : leur IC est peu fiable.
- `--results-json` : métriques du jeu évalué sous `eval` (`val` est gardé
  pour compatibilité, même contenu, y compris quand `--eval-split test`), et
  un `manifest` : commit du code, empreinte du checkpoint, version du
  prétraitement, réglages de la tête, tailles des jeux, versions de Python,
  torch et NumPy.
- Contrôle qualité : sonde sur 50 images, sans rien retirer. Sur données
  réelles, il lit le fichier d'origine : résolution avant redimensionnement,
  flou sur la rétine recadrée à 512 px, sans le bord du disque. Seuil de flou
  calibré (`DEFAULT_BLUR_THRESHOLD` = 4,16, `scripts/calibrate_quality.py`,
  `results/quality_calibration.json`) : 2e percentile des images
  d'entraînement ODIR acceptables. Il détecte le flou franc, pas les autres
  défauts de qualité (exposition, artefacts).

### Diagnostic d'exposition

Diagnostic exploratoire d'exposition, sans nouvelle règle de rejet :
[protocole et commande](QUALITE_EXPOSITION.md), sur le train ODIR uniquement.

### Comparer deux variantes

Les nouveaux JSON de `compare_predictions.py`, `external_validation.py`,
`aptos_device_check.py`, `robustness_checks.py`, `domain_remedies.py`,
`device_recalibration.py`, `occlusion_population.py`, `finetune_analysis.py` et
`finetune_retfound.py` enregistrent aussi un champ `run` : commit (suffixé
`-dirty` si des fichiers suivis sont modifiés), Python et versions de NumPy,
scikit-learn, torch et timm. Il décrit l'exécution qui produit le rapport,
sans établir à lui seul la provenance des artefacts d'entrée. Les anciens JSON
restent inchangés. Avec `finetune_retfound.py --external-only`, la nouvelle
évaluation est tracée dans `external_runs`, avec l'empreinte de l'artefact chargé,
sans remplacer le `run` d'entraînement ni l'inventer s'il était absent.

Sur la validation ODIR, une AUROC par classe a un IC de ±0,03 à ±0,09 :
deux runs ne se comparent pas en regardant leurs chiffres séparés.
`scripts/compare_predictions.py` calcule la différence **appariée** (mêmes
images, mêmes tirages de patients pour les deux runs), bien plus précise :

```bash
python scripts/compare_predictions.py results/pred_odir_none_val.npz \
    results/pred_odir_crop-mask_val.npz --json results/compare_odir_val.json
```

Un écart n'est retenu que si son IC exclut 0. Toujours sur la validation.

### Google Colab (GPU gratuit)

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sumarc183-design/visual-health-platform/blob/main/notebooks/colab_baseline_retfound.ipynb)

`GPU T4` dans le type d'exécution, token HuggingFace dans les Secrets Colab
sous le nom `HF_TOKEN`, puis `Tout exécuter`. Le notebook récupère les poids,
télécharge RFMiD ou ODIR, évalue les variantes de prétraitement sur la
validation (cache d'embeddings sur Google Drive) et les compare, produit les
planches Grad-CAM et d'occlusion, puis, si `RUN_TEST = True`, le chiffre
final sur le test.

### Prétraitement commun (`crop-mask`)

Avec `--preprocess none` (comportement d'origine), chaque image est redimensionnée
directement en 224×224 : une photo rectangulaire devient un ovale plus ou
moins aplati selon l'appareil. Or ODIR mélange 87 formats d'image et
certains sont très liés à une maladie (60 % des images 3456×3456 sont des
glaucomes, contre 4,9 % en moyenne) : le modèle peut reconnaître l'appareil
plutôt que la maladie, ce que le test d'occlusion a montré sur la DMLA.

`--preprocess crop-mask` (`src/data/fundus_preprocess.py`, **défaut**) rend la géométrie
identique pour toutes les images :

1. recadrage sur le champ rétinien (seuils sur les marges noires et les
   bandes blanches de remplissage, plus long bloc continu de rétine) ;
2. carré par ajout de noir, sans déformer ;
3. masque commun : disque (97 % du demi-côté, efface liseré et encoche)
   coupé en haut et en bas à 89 % du demi-côté. 19 % des images ODIR sont
   tronquées en haut et en bas par l'appareil ; à 0,89, 90 % d'entre elles
   ont exactement la même forme, pour environ 5 % de rétine perdue sur les
   images complètes.

Le prétraitement est enregistré dans la tête (`--save-head`) : Grad-CAM et
l'occlusion rechargent les images de la même façon.

## Notebooks et dépôt privé

Les notebooks clonent le dépôt GitHub. Si le dépôt est privé, créer un jeton GitHub à
granularité fine, limité à ce dépôt et en lecture seule (« Contents : Read-only »), et
l'ajouter aux Secrets Colab ou Kaggle sous le nom `GITHUB_TOKEN`. Le jeton n'est jamais
affiché, même si le clonage échoue. Pour rejouer un run à l'identique, remplacer
`REVISION = "main"` par le commit voulu.

Traçabilité (audit du 15 nov., constat 10) : le zip de sortie contient
`run_manifest.json` (commit réellement utilisé, fichiers suivis modifiés, plateforme, GPU,
versions principales et `pip freeze` complet, empreinte de chaque fichier). Avec
`REVISION = "main"`, c'est ce commit enregistré qui permet de rejouer le run. Une
installation `pip` qui échoue arrête le notebook, et la copie du dépôt n'est pas
réinitialisée (`reset --hard`) si elle contient des modifications locales. Trois notebooks
historiques n'ont pas de manifeste : `colab_baseline_retfound` (baseline du 4 nov.),
`colab_aptos_formats` et `kaggle_gpu_checks` ; leurs résultats sont antérieurs au
manifeste et ils ne servent plus aux analyses en cours.

## Validation externe (APTOS 2019)

Pour savoir si la détection de la rétinopathie diabétique tient sur une
base externe (autres patients et annotateurs que RFMiD et ODIR) :

1. **GPU** : `notebooks/kaggle_external_aptos.ipynb` (titre Kaggle :
   « Visual Health — embeddings APTOS (validation externe) »), avec la
   compétition `aptos2019-blindness-detection` en input (règlement à
   accepter une fois). Il calcule les embeddings `crop-mask` des 3 662
   images annotées (`scripts/extract_embeddings.py`, même extraction que
   `run_baseline.py`) ; ~10 min sur T4.
2. **CPU, en local** : placer `aptos_crop-mask_224_RETFound_mae_natureCFP.npz`
   et `aptos_labels.csv` dans `embeddings/`, puis

```bash
python scripts/external_validation.py --rfmid-root data/raw/rfmid --odir-root data/raw/odir \
    --embeddings embeddings --out results/external_aptos.json
```

**EyePACS** (seconde base externe, où le format d'image est peu lié au diagnostic) : `notebooks/colab_external_eyepacs.ipynb` (titre Colab :
« Visual Health — embeddings EyePACS (validation externe) »), 2 500
patients tirés au hasard (~5 000 images), puis
`external_validation.py --external eyepacs --out results/external_eyepacs.json`
(bootstrap et plis groupés par patient).

Têtes « rétinopathie diabétique » entraînées sur RFMiD, sur ODIR et sur les
deux ; seuils choisis sur la validation de la base d'origine ; sur la base externe,
AUROC (toute rétinopathie, stade ≥ 1, et rétinopathie à adresser, stade
≥ 2), sensibilité et spécificité aux seuils hérités, part détectée par
stade. Rien n'est réglé sur APTOS.

## Fine-tuning partiel de RETFound

`scripts/finetune_retfound.py` entraîne les 4 derniers blocs du ViT-L et la
tête sur RFMiD (configuration fixée à l'avance, sans recherche
d'hyperparamètres : AdamW, lr 2e-5 pour les blocs et 1e-3 pour la tête,
augmentations de couleur et de géométrie avec le masque commun réappliqué,
epoch retenue sur la validation). Il lit une fois le test RFMiD et prédit
sur APTOS (`--aptos-root`) en relevant le format d'image.

1. **GPU** : `notebooks/colab_finetune_retfound.ipynb` (titre Colab :
   « Visual Health — fine-tuning partiel RETFound (RFMiD + APTOS) »),
   ~45-60 min sur T4, secrets `HF_TOKEN` et `KAGGLE_API_TOKEN`.
2. **CPU, en local** : placer le contenu du zip dans `results/finetune/`,
   puis

```bash
python scripts/finetune_analysis.py --finetune-dir results/finetune --rfmid-root data/raw/rfmid \
    --embeddings embeddings --out results/finetune_analysis.json
```

Différence appariée avec la tête linéaire figée (validation, test) ; sur
APTOS, AUROC globale et à format égal pour les deux modèles, leurs
différences appariées et l'AUROC par format (bootstrap par groupes de
doublons). Les poids (`finetune_rfmid.pt`, plusieurs centaines de Mo) restent
sur Colab : seules les prédictions et `finetune_rfmid.json` sont versionnées.

## RETFound-Green et fine-tuning sur EyePACS

`notebooks/colab_green_finetune_eyepacs.ipynb` (titre Colab : « Visual Health
— RETFound-Green et fine-tuning sur EyePACS »), ~2 h sur T4, secrets
`HF_TOKEN` et `KAGGLE_API_TOKEN`, deux téléchargements. Le test RFMiD n'y est
pas relu. Sur Kaggle : `notebooks/kaggle_green_finetune_eyepacs.ipynb` (titre :
« Visual Health — RETFound-Green et fine-tuning sur EyePACS »), données en
input et `Save & Run All`. En local :

```bash
# visual_health_green.zip : les .npz dans embeddings/
python scripts/green_analysis.py --rfmid-root data/raw/rfmid --embeddings embeddings \
    --out results/green_analysis.json
# visual_health_finetune_eyepacs.zip : le contenu dans results/finetune_eyepacs/
python scripts/finetune_analysis.py --finetune-dir results/finetune_eyepacs --rfmid-root data/raw/rfmid \
    --embeddings embeddings --out results/finetune_eyepacs_analysis.json
```

## Confirmation sur DDR

Protocole fixé avant tout calcul : `scripts/confirmation_ddr.py`. DDR (gradation,
données officielles des auteurs, voir « Reprendre sur un autre ordinateur ») est envoyé
comme dataset Kaggle privé (`ddr_dr_grading.zip`, images non recompressées).
`notebooks/kaggle_confirmation_ddr.ipynb` (titre Kaggle : « Visual Health — confirmation
sur DDR (Kaggle) ») vérifie que le dataset est identique à l'archive officielle
(`inventory_digest`), puis calcule les embeddings RETFound et Green. En local :

```bash
# visual_health_ddr_embeddings.zip : le contenu dans embeddings/
python scripts/confirmation_ddr.py --rfmid-root data/raw/rfmid --embeddings embeddings \
    --out results/confirmation_ddr.json
```

Exécuté le 12 novembre (deux runs Kaggle, embeddings identiques ; ~11 min d'analyse
sur CPU) : critère confirmé, voir le README.

## Localisation des lésions (IDRiD)

Les modèles regardent-ils les lésions ? `notebooks/kaggle_localization_idrid.ipynb`
(titre Kaggle : « Visual Health — localisation des lésions sur IDRiD »), ~15 min
sur T4, dataset `aaryapatel98/indian-diabetic-retinopathy-image-dataset` en
input. Contenu du zip dans `results/localization/`, puis, avec IDRiD en local :

```bash
python scripts/localization_analysis.py --data-root <IDRiD> --maps-dir results/localization \
    --out results/localization_idrid.json
```

**À résolution égale** : `notebooks/kaggle_green_224.ipynb` (titre Kaggle : « Visual
Health — RETFound-Green à 224 px »), puis `green_analysis.py --green-size 224 --out
results/green_analysis_224.json`. RETFound à 384 px :
`notebooks/kaggle_retfound_384.ipynb` (titre Kaggle : « Visual Health — RETFound à 384
px »), puis `green_analysis.py --retfound-size 384 --out results/green_analysis_retfound384.json`.

## Prédire sur une image nouvelle

```bash
python predict.py image1.jpg image2.png --head heads/odir_crop-mask_head.pt \
    --checkpoint third_party/retfound/checkpoints/RETFound_mae_natureCFP.pth \
    --thresholds results/decision_odir.json --policy f1 --out predictions.json
```

`--out` écrit `{"schema", "provenance", "predictions"}` (schéma
`visual-health/predictions-v2`, 23 nov.) : la provenance donne la tête, le checkpoint et le
fichier de seuils avec leurs empreintes, la politique, la préparation des images, le routeur
et le commit ; chaque prédiction porte l'empreinte du contenu de son image (`image_sha256`).
Deux runs sur des chaînes différentes, ou une image remplacée au même chemin, se
distinguent ainsi sur l'export seul.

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

Dépistage RD (tête Green RFMiD + EyePACS ; le script vérifie qu'elle redonne exactement
le seuil et les mesures sur DDR de `results/dr_screening_sensitivity.json`) :

```bash
python scripts/save_dr_screening_head.py --rfmid-root data/raw/rfmid --embeddings embeddings \
    --checkpoint third_party/retfound_green/retfoundgreen_statedict.pth
python predict.py image1.jpg --dr-screening
```

Peau (aide en dermoscopie, 8 classes ISIC 2019 ; contrôle de flou propre à la peau,
calibré par `scripts/calibrate_skin_quality.py`). Tête servie depuis le 20 novembre :
PanDerm-Large appris sur ISIC 2019 (« P »), seuil « sensibilité » de la validation ISIC
2019, enregistrée et vérifiée par `scripts/save_panderm_skin_head.py` ; poids PanDerm
dans `third_party/panderm/panderm_large.pth`. L'ancienne tête DINOv2-B
(`heads/isic2019_dinov2b_head.pt`) reste utilisable avec `--head`. Le routeur, actif par défaut,
avertit si l'image ne ressemble pas au type de la tête (`--no-modality-check` pour le
désactiver) :

```bash
python predict.py lesion.jpg --skin
```

Localisation (`--explain DOSSIER`, 20 novembre) : pour chaque maladie positive (trois au
plus, `--explain-max`), une planche PNG montre l'image et, à droite, en cyan, au plus 5 %
des pixels, ceux dont le masquage fait le plus baisser le score (carte d'occlusion, carré
de 1/7 de l'image ; moins si peu de pixels ont un effet positif, aucun s'il n'y en a pas).
Chaque planche porte le nom de l'image, son extension et une empreinte de son chemin : deux
images de même nom ne s'écrasent pas ; le JSON donne aussi la part de l'effet hors de la rétine (un fort pourcentage
signale un raccourci possible). Environ 20 s par carte avec Green sur ce PC (processeur).
Ce n'est pas une segmentation : sur IDRiD, les cartes de Green suivent les lésions mieux que
leur seule position, mais l'accord reste modeste (AUROC au pixel 0,66) ; rien n'est mesuré
pour les autres maladies ni pour la peau. `predict.py` redonne les cartes de cette mesure
(écart ≤ 2×10⁻⁵ sur les 3 images disponibles sur ce PC,
[contrôle](../results/predict_check_explain.json)).

```bash
python predict.py mon_fond_d_oeil.jpg --dr-screening --explain cartes/
```

Même chaîne que l'entraînement (`src/pipeline/inference.py`, testé pour
redonner exactement les probabilités de `run_baseline.py` ; Green : écart
≤ 6×10⁻⁶ sur 20 images avec les vrais poids,
[contrôle](../results/predict_check_rfmid_green.json)) : contrôle qualité sur
le fichier d'origine, prétraitement et taille d'image lus dans la tête, modèle
figé, tête, puis décision par maladie.

- `--thresholds` : seuils choisis sur la validation par
  `scripts/decision_metrics.py`. `--policy f1` : compromis entre maladies
  ratées et fausses alertes ; `--policy sensitivity` : dépistage
  (sensibilité ≥ 0,90 visée), beaucoup plus de fausses alertes. Sans
  fichier de seuils : probabilités seules. Les seuils publiés valent pour
  les têtes du run publié (crop-mask, 30 epochs, graine 42).
- Maladies en preuve insuffisante (moins de 10 cas) : probabilité sans
  décision.
- `--reject-unusable` : une image qui échoue au contrôle qualité n'est pas
  passée dans le modèle (par défaut, l'échec est signalé et le résultat
  donné).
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

## Reprendre sur un autre ordinateur

`git clone` ne suffit pas : données, poids, caches et plusieurs fichiers de résultats
restent hors de Git (taille ou licence). État au 11 novembre 2026, environ 33 Go.

Les têtes `heads/*.pt` sont dans Git depuis le 11 novembre : `predict.py` marche dès le
clone, avec les poids de base. **Le plus simple** : copier le dossier du projet entier (disque externe, ou Assistant
de migration entre deux Mac), puis vérifier avec `pytest`. À défaut,
copier au moins ce qui coûte cher à refaire :

| Élément local | Taille | Si on ne le copie pas |
|---|---|---|
| `embeddings/`, `embeddings_derm/` (caches) | 0,3 Go | Recalcul : plusieurs heures CPU, ou Kaggle pour APTOS/EyePACS |
| Résultats ignorés : `results/*.npz` listés dans `.gitignore`, `results/finetune*/`, `results/localization/localization_*.npz` | 0,4 Go | Relancer les scripts ou notebooks correspondants |
| `docs/AUDIT.md`, `AGENTS.md` (jamais commités) | < 1 Mo | Perdus : à copier |
| `third_party/` (DINOv2-B, PanDerm, RETFound-Green) | 1,7 Go | Retélécharger (ci-dessous) |
| `data/raw/` | 35 Go | Retélécharger (ci-dessous) |

Sources pour retélécharger :

| Données ou poids | Source |
|---|---|
| RFMiD, ODIR | `python scripts/download_rfmid_odir.py --out data/raw` (Kaggle, sans compte) |
| DeepDRiD | `git clone https://github.com/deepdrdoc/DeepDRiD data/raw/deepdrid` |
| MedMNIST+ (routeur) | [Zenodo 10519652](https://zenodo.org/records/10519652), fichiers `*mnist_128.npz` / `*_224.npz` dans `data/raw/medmnist/` |
| ISIC 2019 (CSV, images du routeur) | `scripts/download_isic.py` |
| Imagenette (routeur) | `imagenette2-320` de fast.ai, dans `data/raw/modality/imagenette/` |
| SLICE-3D Permissive | [ISIC Challenge Datasets](https://challenge.isic-archive.com/data/), trois fichiers `ISIC_2024_Permissive_Training_*` |
| IDRiD (localisation) | Kaggle `aaryapatel98/indian-diabetic-retinopathy-image-dataset` via `kagglehub`, rangé dans `~/.cache/kagglehub` (hors du dossier du projet : à copier aussi, ou retélécharger) |
| DDR (gradation, confirmation) | [Google Drive des auteurs](https://github.com/nkicsl/DDR-dataset), 10 morceaux réunis en `DDR-dataset.zip`, SHA-256 attendu `a50cf62cf68031e7ebde6312e17a3c65ce5f7aa2294f7f4c3484bf1ac54e9178` ; extraire `DDR-dataset/DR_grading/` dans `data/raw/ddr/`. Copie vérifiée : dataset Kaggle privé `marco865/ddr-grading-officiels` (empreinte d'inventaire `b05f6d17…`, contrôlée par le notebook). Images locales supprimées le 12 nov. après l'analyse ; les embeddings restent dans `embeddings/` |
| IDRiD (gradation, confirmation) | [IEEE DataPort](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid), partie « B. Disease Grading » ; extraire dans `data/raw/idrid_grading/` |
| Messidor-2 (confirmation principale) | Images : formulaire [ADCIS](https://www.adcis.net/en/third-party/messidor2/), archive en 4 morceaux `IMAGES.zip.001`–`.004` (réunis par `cat`) et liste des examens `messidor-2.csv` ; notes : Kaggle `google-brain/messidor2-dr-grades` (`messidor_data.csv`) ; le tout dans `data/raw/messidor2/` |
| ISIC 2020 (peau, validation externe) | Kaggle `cdeotte/jpeg-melanoma-256x256` via `kagglehub` ; dans `data/raw/isic2020/` |
| MILK10k (peau, transfert) | [ISIC Challenge Datasets](https://challenge.isic-archive.com/data/), MILK10k : `metadata.csv`, `supplements/training_gt.csv` et images ; dans `data/raw/milk10k/` |
| DERM12345 (peau, validation externe) | Archive ISIC, collection 399 (CC BY) : `metadata.csv` et `images/<isic_id>.jpg`, téléchargés par l'API `api.isic-archive.com/api/v2` ; dans `data/raw/derm12345/` |
| PAD-UFES-20 (peau, smartphone) | [Mendeley Data](https://data.mendeley.com/datasets/zr7vgbcyr2/1), « Download All » : `zr7vgbcyr2-1.zip`, SHA-256 `e8c7e17bac1698c97e44d4096ec20ac1b91c135285c1446b7b2e7ebbc9be933c` ; dans `data/raw/pad_ufes20/`, extraire `metadata.csv` et les trois `imgs_part_*.zip` |
| RETFound | `scripts/download_retfound_checkpoint.py` (jeton Hugging Face) |
| RETFound-Green | release v0.1 du [dépôt de l'auteur](https://github.com/justinengelmann/RETFound_Green) (SHA-256 vérifié par les notebooks) |
| DINOv2, PanDerm | [DINOv2](https://github.com/facebookresearch/dinov2), [PanDerm](https://github.com/SiyuanYan1/PanDerm) ; noms de fichiers attendus dans `third_party/` |

Les poids DINOv2-B locaux ont l'empreinte `ba7954cb2db99604` : un fichier retéléchargé
peut en avoir une autre (voir `DERMATOLOGIE.md`). Constaté le 16 novembre : la version
timm retéléchargée (`ed724e34e19dc3b6`) donne les mêmes embeddings (cosinus 1,0000 sur
5 images officielles d'ISIC 2019), mais la tête peau et le routeur la refusent, car ils
n'acceptent que l'empreinte enregistrée. **Recopier le fichier d'origine** plutôt que le
retélécharger.

### Contrôle des images avant une analyse de confirmation (obligatoire)

Les caches gardent l'empreinte de chaque image source, mais ne la comparent pas à chaque
lecture : tout recalculer coûterait environ 35 min sur ce PC (19 nov., 21 caches). Après
toute copie ou tout nouveau téléchargement de données, et **avant chaque analyse de
confirmation**, lancer :

```bash
python scripts/verify_cache_sources.py --only <bases utilisées> --out results/cache_sources_check.json
python scripts/panderm_snapshot.py --check ...   # études PanDerm : mêmes arguments que l'instantané
```

Le premier échoue (code 1) si une image a changé, si une clé n'a pas pu être contrôlée,
si un dossier manque ou si aucun cache n'a été contrôlé (dossier vide, filtre sans
correspondance) ; il affiche le nombre de caches contrôlés et non couverts ; le second, si une annotation, une liste de patients ou un embedding
des études PanDerm a changé. Garder le bilan avec les résultats de l'analyse. Non couverts
(images absentes de ce PC ou fabriquées à la volée) : APTOS, EyePACS, DDR, routeur, qualité.

### Installation sous Windows 11 (sans GPU NVIDIA)

Testé par la CI depuis le 12 novembre (job `test-windows`, Python 3.12, tests rapides).
Dans PowerShell, après avoir installé [Python 3.12](https://www.python.org/downloads/)
(case « Add python.exe to PATH ») et [Git](https://git-scm.com/download/win) :

```powershell
git clone https://github.com/sumarc183-design/visual-health-platform.git
cd visual-health-platform
[Environment]::SetEnvironmentVariable('PYTHONUTF8', '1', 'User')   # une fois, puis rouvrir le terminal
python -m venv .venv
.venv\Scripts\Activate.ps1     # si refusé : Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements-dev.txt
pytest -m "not slow"
```

`PYTHONUTF8=1` : sans lui, Python écrit la console en cp1252 sous Windows et les scripts
s'arrêtent sur « − » ou « ≥ » quand la sortie est redirigée (`> log.txt`, `| tee`). Les
fichiers, eux, sont toujours lus et écrits en UTF-8 (`encoding="utf-8"` imposé par la
règle ruff `PLW1514`) et en fins de ligne LF (`.gitattributes`).

Puis recopier depuis le disque externe les éléments hors Git du tableau ci-dessus
(`data/raw/`, `embeddings*/`, `third_party/`, résultats ignorés, `docs/AUDIT.md`,
`AGENTS.md`). Sans GPU, tout ce qui part d'embeddings en cache tourne sur le
processeur ; les extractions lourdes (RETFound sur une nouvelle base, fine-tuning)
restent sur Kaggle, comme sur le Mac. `scripts/setup_retfound.sh` se lance depuis Git
Bash (installé avec Git).

Passage effectif du Mac au PC Windows (16-17 novembre) : sans disque externe, les
éléments hors Git sont passés par Google Drive en 6 lots de moins de 8 Go. Chaque lot
porte la liste de ses fichiers avec leurs tailles ; il a été comparé à cette liste,
fusionné sans rien écraser, puis effacé du Drive. Le cache Kaggle va dans
`%USERPROFILE%\.cache\kagglehub` (IDRiD pour la localisation). Une base peut être
répartie sur deux lots, et le cache Kaggle contient des chemins de plus de 260
caractères (utiliser `robocopy` plutôt que l'Explorateur). Résultat : 12 bases dans
`data/raw/` (37,5 Go), `pytest` complet à 224 tests réussis sur le processeur, et
prédictions vérifiées pour le fond d'œil (RETFound, Green) et la peau (DINOv2-B).

## Tests

```bash
pytest tests/ -v                 # unitaires + bout-en-bout (quelques minutes sur CPU)
pytest tests/ -m "not slow"      # unitaires seulement
ruff check . && ruff format --check .
```

- **Synthétique** (`scripts/generate_synthetic_fundus_dataset.py`) : bruit +
  vignettage, pas de vraie physiologie ; fait tourner contrôle qualité →
  RETFound → classification → Grad-CAM. Utilisé par la CI, qui n'a pas les
  ~10 Go de données réelles.
- **Données réelles** (`tests/test_real_datasets.py`, si `data/raw/{rfmid,odir}/`
  existe) : pipeline sur 16 images RFMiD + 16 ODIR, script Grad-CAM sur la
  validation RFMiD, concordance des étiquettes ODIR par œil avec les
  diagnostics patient. Poids aléatoires (le checkpoint n'est pas versionné) :
  plomberie, pas performance.

## Points techniques

Le vrai checkpoint `RETFound_mae_natureCFP` se charge avec 2 clés absentes
(`fc_norm`, créée à neuf comme dans le fine-tuning officiel) et 106 clés du
décodeur MAE ignorées. La CI vérifie avec un checkpoint synthétique : forward
pass (303 M paramètres, conforme au ViT-L/16), clés `model`/`teacher`,
interpolation des position embeddings (224 → 256), tête multi-label, Grad-CAM.

`configs/config.yaml` est un fichier de référence, non lu par les scripts :
les runs réels utilisent les arguments de `run_baseline.py`.
