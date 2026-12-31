# Installation et poste de travail

Installer le projet, récupérer les poids RETFound, reprendre sur un autre ordinateur, lancer les tests. Retour au [guide](../GUIDE.md).

## Installation

### Version candidate 1.7.0rc1

Les poids restent hors de la wheel. Vérifier les droits de chaque fichier avant toute installation.
Sur un poste autorisé, installer la wheel dans un environnement isolé avec les dépendances figées.
Pour un poste déconnecté, préparer au préalable les wheels correspondant à son OS et à sa version
de Python. Les chemins ci-dessous utilisent Bash et un dossier privé désigné par `RACINE`.

```bash
python -m pip install --no-index --find-links "$PAQUETS" visual-health-platform==1.7.0rc1
vh-check --root "$RACINE" --profiles dr_screening router patient grade maps
vh-demo --root "$RACINE"
```

Le [manifeste](../../src/pipeline/artifacts.json) énumère fichiers et SHA-256. Pour la peau seule,
vérifier `--profiles skin router`. La démo vérifie automatiquement les profils installés. Le
glaucome est une option locale hors distribution. En cas de divergence, restaurer le fichier
autorisé depuis une sauvegarde de la même version. Conserver l’environnement, les poids et les
recalages précédents pour revenir à la version antérieure. Ne pas mélanger les seuils des modèles.
Pour la recette visuelle facultative, installer Playwright et Chromium séparément puis lancer
`python scripts/recette_navigateur.py` (ou définir `VH_BROWSER` vers un navigateur Chromium local).

### Poste mesuré : temps et mémoire

Mesure du 29 décembre 2026 sur le PC du projet (Windows 11, Intel Core i9-13900H, 14 cœurs, 32 Go,
sans GPU), machine libre, `demo.Analyzer` dans un processus neuf par usage, 1 image puis 30 :

| Usage | Première analyse (chargement compris) | Analyses suivantes, médiane / p95 | Mémoire de pointe |
|---|---:|---:|---:|
| Rétinopathie (K1), sans carte | 17,0 s | 1,7 s / 2,3 s | 1,3 Go |
| Rétinopathie (K1), carte des zones | 12,7 s | 2,5 s / 3,2 s | 1,3 Go |
| Peau (PanDerm-Large) | 27,1 s | 2,2 s / 3,1 s | 3,0 Go |
| Glaucome (RETFound, tête locale) | 37,1 s | 1,9 s / 3,0 s | 9,9 Go |

La première analyse paie le chargement des poids ; `demo.py --precharger` le fait avant
l'ouverture de la page. Le glaucome a dépassé 9 Go de mémoire ; les autres usages sont restés sous
3 Go. Ces chiffres valent pour ce poste : les mesurer de nouveau sur le poste du site.

Dans la page, le temps vu par l'utilisateur est plus long : le 31 décembre, avec les quatre
modèles préchargés (`demo.py --precharger`, 2 min 18 s disque à froid), il a fallu de 4 à 7 s
entre l'envoi de l'image et l'affichage du résultat, sur les sept images de la démonstration
(0,4 à 5 millions de pixels, carte des zones comprise pour la rétine ; Edge, deux passages).

### Mise à jour et retour à la version précédente

1. **Avant la mise à jour**, garder l'environnement Python en place (ou sa liste figée), les poids,
   les têtes et seuils de la version en service, et chaque recalage actif avec sa copie
   `.previous`. Noter la version (`pip show visual-health-platform`) et le résultat de `vh-check`.
2. **Mettre à jour** dans un nouvel environnement isolé, avec la wheel de la nouvelle version, puis
   lancer `vh-check` sur les profils utilisés. Ne passer en service qu'après ce contrôle.
3. **Revenir en arrière**, selon le problème :
   - autre version du logiciel : réactiver l'ancien environnement, ou réinstaller la wheel
     précédente, jointe à sa [version publiée](https://github.com/sumarc183-design/visual-health-platform/releases/tag/v1.6.0)
     (`pip install visual_health_platform-1.6.0-py3-none-any.whl` pour le dépistage V), puis `vh-check` ;
   - dépistage seulement, sans changer de logiciel : V reste disponible dans 1.7.0rc1 avec
     `--head heads/dr_screening_green_head.pt --checkpoint third_party/retfound_green/retfoundgreen_statedict.pth
     --thresholds results/decision_dr_screening.json --policy sensitivity` (vérifié le 29 déc.) ;
   - recalage d'un site : relancer avec la copie `actif.json.previous`, ou sans
     `--site-calibration` ([guide de prédiction](prediction.md)).
4. **Après tout retour**, relancer `vh-check` et une image de contrôle dont le score est connu, puis
   noter la version, la date et la raison.

### Développement depuis les sources

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows (Git Bash) ; Linux et macOS : .venv/bin/activate
pip install -r requirements-dev.txt   # dépendances + pytest + ruff
pre-commit install                    # optionnel : lint et format à chaque commit
pip install -e . --no-deps            # optionnel : commandes vh-predict et vh-baseline, import de src/ partout
```

Poste de travail actuel : Windows 11 sans GPU NVIDIA, voir
[Installation sous Windows 11](#installation-sous-windows-11-sans-gpu-nvidia) ; les
commandes de ce guide sont écrites pour Bash (Git Bash sous Windows, Linux, macOS).

Python 3.10 ou plus. `requirements.txt` borne chaque dépendance à la version
majeure validée (Windows 11, Kaggle et Colab ; Mac Intel jusqu'au 16 novembre 2026).
Pour reproduire exactement l'environnement validé sur ce poste (Windows 11, Python 3.12,
CPU), `requirements-lock.txt` fige chaque version :
`pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu`.

Index des scripts par thème (données, rétine, peau, qualité, routeur, localisation) :
[scripts/README.md](../../scripts/README.md).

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

**Attributions** : voir [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

## Reprendre sur un autre ordinateur

`git clone` ne suffit pas : données, poids, caches et plusieurs fichiers de résultats
restent hors de Git (taille ou diffusion non prévue). État au 29 décembre 2026 : 28 bases dans `data/raw/`, 67 Go au total.

Les têtes `heads/*.pt` sont dans Git depuis le 11 novembre : `predict.py` marche dès le
clone, avec les poids de base. **Le plus simple** : copier le dossier du projet entier (disque externe ou sauvegarde
OneDrive), puis vérifier avec `vh-check` et `pytest`. À défaut,
copier au moins ce qui coûte cher à refaire :

| Élément local | Taille | Si on ne le copie pas |
|---|---|---|
| `embeddings/`, `embeddings_derm/` (caches) | 0,3 Go | Recalcul : plusieurs heures CPU, ou Kaggle pour APTOS/EyePACS |
| Résultats ignorés : `results/*.npz` listés dans `.gitignore`, `results/finetune*/`, `results/localization/localization_*.npz` | 0,4 Go | Relancer les scripts ou notebooks correspondants |
| `third_party/` (DINOv2-B, PanDerm, RETFound-Green) | 1,7 Go | Retélécharger (ci-dessous) |
| `third_party/k1/k1_convnext_tiny.pt` (réseau classique K1, dépistage servi) | 0,1 Go | **À sauvegarder** : produit par `scripts/modele_classique.py` (GPU), pas publié (communiqué sur demande, par courriel : voir [Contact](../../README.md#contact)) ; un réentraînement ne redonne pas forcément les mêmes poids (empreinte `3ba3997dfb046538` exigée). Copie aussi dans `embeddings/k1_k3/` |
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
| FDR26 (Maroc) | [Zenodo 23101200](https://doi.org/10.5281/zenodo.23101200) ; dans `data/raw/fdr26/` |
| Jichi (Japon) | [figshare 4879853](https://doi.org/10.6084/m9.figshare.4879853.v1), MD5 de l'archive vérifié ; dans `data/raw/jichi/` |
| MMRDR (Chine) | [figshare 29423747](https://doi.org/10.6084/m9.figshare.29423747.v2), MD5 de figshare ; dans `data/raw/mmrdr/` |
| SUSTech-SYSU (Chine) | [figshare 12570770](https://doi.org/10.6084/m9.figshare.12570770.v1), MD5 de figshare ; dans `data/raw/sustech_sysu/` |
| Paraguay | [Zenodo 4891308](https://zenodo.org/records/4891308), MD5 de Zenodo ; dans `data/raw/paraguay_dr/` |
| TJDR (localisation) | [dépôt des auteurs](https://github.com/NekoPii/TJDR) ; dans `data/raw/tjdr/` |
| Glaucome : AIROGS Lite, PAPILA, HYGD, Chákṣu | [Zenodo 7056954](https://zenodo.org/records/7056954), [figshare PAPILA](https://doi.org/10.6084/m9.figshare.14798004.v1), [PhysioNet HYGD](https://doi.org/10.13026/m92s-0z95), [figshare Chákṣu](https://doi.org/10.6084/m9.figshare.20123135) ; dans `data/raw/airogs_lite/`, `papila/`, `hygd/`, `chaksu/` |
| DDI (peau, photos cliniques) | Stanford AIMI, après accord d'usage ; dans `data/raw/ddi/` |
| RETFound | `scripts/download_retfound_checkpoint.py` (jeton Hugging Face) |
| RETFound-Green | release v0.1 du [dépôt de l'auteur](https://github.com/justinengelmann/RETFound_Green) (SHA-256 vérifié par les notebooks) |
| DINOv2, PanDerm | [DINOv2](https://github.com/facebookresearch/dinov2), [PanDerm](https://github.com/SiyuanYan1/PanDerm) ; noms de fichiers attendus dans `third_party/` |
| K1 (ConvNeXt-Tiny réentraîné) | Non publié : sur demande à [sumarc183@gmail.com](mailto:sumarc183@gmail.com), copie sauvegardée, ou `scripts/modele_classique.py` puis `scripts/save_k1_head.py` (nouvelle tête et nouveaux seuils si l'empreinte change) |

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

Testé par la CI depuis le 12 novembre (job `test-windows`, Python 3.12, tests rapides) ;
à la demande depuis le 8 décembre (`gh workflow run CI`), à lancer avant chaque version.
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
OMP_NUM_THREADS=1 pytest tests/ # complet : environ 25 min sur ce PC (sans OMP_NUM_THREADS=1, plusieurs heures)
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

**Ce que `predict.py` et la démo chargent réellement** (aucun YAML) : la tête
`heads/*.pt`, qui embarque son contrat (modèle figé, taille d'image, prétraitement et sa
version, empreinte du checkpoint attendu) ; le fichier de seuils `results/decision_*.json`,
lié à la tête par empreinte ; les poids du modèle figé sous `third_party/`, refusés si leur
empreinte ne correspond pas au contrat ; et les options de la ligne de commande.
`--dr-screening` et `--skin` choisissent tête et seuils dans le registre
(`src/pipeline/registry.py`). La provenance de chaque export (`--out`) donne les fichiers
effectivement chargés et leurs empreintes.
