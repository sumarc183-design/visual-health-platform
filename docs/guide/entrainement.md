# Entraînement et notebooks

Baseline, comparaisons, prétraitement commun, Colab et notebooks Kaggle. Retour au [guide](../GUIDE.md).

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
[protocole et commande](../QUALITE_EXPOSITION.md), sur le train ODIR uniquement.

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

## Réseau classique K1 (tous les poids réappris)

K1, servi par `--dr-screening` depuis le 29 décembre 2026, est le seul modèle réappris en entier.
Recette fixée avant calcul ([plan](../plans/valeur_ajoutee.md), docstring de
`scripts/modele_classique.py`) : ConvNeXt-Tiny pré-entraîné sur ImageNet, une sortie « toute
rétinopathie », images RFMiD et EyePACS en 392 px `crop-mask`, AdamW (taux 1e-4, weight decay 0,05),
mini-batchs de 16, 10 époques (une de montée, puis décroissance en cosinus), époque retenue sur la
validation EyePACS. Le calcul se fait sur GPU (`notebooks/kaggle_modele_classique.ipynb`) ; le
réseau obtenu est ensuite coupé en corps figé et dernière couche par `scripts/save_k1_head.py`
([guide de prédiction](prediction.md)). Un nouvel entraînement ne redonne pas forcément les mêmes
poids : la version servie est reconnue à son empreinte `3ba3997dfb046538`.

## Notebooks : clonage et traçabilité

Les notebooks clonent le dépôt GitHub. Sans accès public au dépôt, créer un jeton GitHub à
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
