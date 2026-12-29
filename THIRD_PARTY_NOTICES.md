# Attributions et licences

Visual Health Platform : © 2026 Marc Su, tous droits réservés ([LICENSE](LICENSE)).
Les fichiers `src/models/retfound_backbone.py` et `src/models/pos_embed.py` sont
adaptés de RETFound. Le dépôt inclut des têtes entraînées. Les poids de base et les jeux d’images sont à obtenir
séparément. Le porteur du projet confirme les accords commerciaux des auteurs du
23 décembre 2026. Les obligations de citation demeurent. Vérifier la portée des accords
pour les fichiers dérivés et pour chaque redistribution dans le
[registre des droits](docs/DROITS_DONNEES.md).

## RETFound (`src/models/retfound_backbone.py`, `src/models/pos_embed.py`)

- Dépôt : https://github.com/rmaphoh/RETFound_MAE
- **Licence d'origine : CC BY-NC 4.0.** Usage commercial accordé par les auteurs le 23 décembre 2026, pour le code et les
  poids préentraînés.

Le code adapté ici se limite à la construction du modèle et au chargement du
checkpoint (architecture + `interpolate_pos_embed`), fidèle à l'original pour
que les checkpoints officiels se chargent sans renommage.

## RETFound-Green (`src/models/retfound_green.py`)

- Engelmann & Bernabeu, « Training a high-performance retinal foundation
  model with half-the-data and 400 times less compute » (arXiv:2405.00117).
- Dépôt : https://github.com/justinengelmann/RETFound_Green
- **Licence d'origine : Justin's Custom Non-Commercial Research Licence (CNCRL).**
  Usage commercial et en entreprise accordé par l'auteur le 23 décembre 2026.
  Les œuvres dérivées doivent créditer le projet.
- Les poids ne sont pas versionnés ici.

## DINOv2 (`src/models/timm_backbones.py`)

- Oquab et al., « DINOv2: Learning Robust Visual Features without Supervision ».
  Dépôt : https://github.com/facebookresearch/dinov2, poids chargés via timm
  (`vit_base_patch14_dinov2.lvd142m` et `vit_large_patch14_dinov2.lvd142m`).
- **Licence : Apache 2.0.** Poids non versionnés ici.

## ConvNeXt (`src/models/convnext_backbone.py`, réseau classique K1)

- Liu et al., « A ConvNet for the 2020s », CVPR 2022. Dépôt : https://github.com/facebookresearch/ConvNeXt
  (licence MIT) ; architecture et poids ImageNet de départ via timm (`convnext_tiny.fb_in22k_ft_in1k`).
- K1 réapprend tous ces poids sur RFMiD + EyePACS (`scripts/modele_classique.py`). Poids de K1 non
  versionnés ici ; seule sa dernière couche (`heads/dr_screening_k1_head.pt`) l'est.

## PanDerm (`src/models/timm_backbones.py`)

- Yan et al., « A multimodal vision foundation model for clinical dermatology »,
  Nature Medicine 2025 (arXiv:2410.15038). Dépôt : https://github.com/SiyuanYan1/PanDerm
- **Licence d'origine : CC BY-NC-ND 4.0**, avec attribution ; usage commercial accordé par les auteurs le 23 décembre 2026. Aucun code ni poids de PanDerm n'est copié ici : le modèle est construit
  avec timm (`beit_large_patch16_224`) et les poids PanDerm-Large sont téléchargés à
  l'exécution depuis le Google Drive des auteurs, sans modification.
- `heads/isic2019_panderm_head.pt` : tête linéaire apprise sur ISIC 2019 au-dessus des
  sorties de PanDerm-Large ; elle ne contient aucun paramètre de PanDerm. Publiée avec
  attribution à PanDerm et à ISIC ; inutilisable sans les poids PanDerm obtenus chez les
  auteurs. Licence revérifiée le
  1er décembre 2026 ; détail dans [DROITS_DONNEES.md](docs/DROITS_DONNEES.md).

## Jeux de données

- **RFMiD** et **ODIR-5K** : téléchargés depuis Kaggle (miroirs publics des
  challenges RIADD et ODIR-2019). Respecter les conditions d'usage propres à
  chaque jeu ; les images ne sont pas versionnées dans ce dépôt.
- **ISIC 2019** (BCN_20000, HAM10000, MSK) : CC BY-NC 4.0, usage commercial accordé le
  23 décembre 2026, à citer selon
  https://challenge.isic-archive.com/data/ ; images non versionnées.
- **DeepDRiD** (Liu et al., « DeepDRiD: Diabetic Retinopathy—Grading and Image Quality
  Estimation Challenge », Patterns 2022) : CC BY-SA 4.0, https://github.com/deepdrdoc/DeepDRiD ;
  notes de qualité utilisées pour le contrôle qualité ; images non versionnées.
- **MedMNIST+** (Yang et al., Scientific Data 2023) : CC BY 4.0,
  https://zenodo.org/records/10519652 ; images d'autres modalités pour le routeur ; non versionnées.
- **IDRiD** (Porwal, Pachade et Kokare) : CC BY 4.0, segmentation utilisée
  pour mesurer la localisation ; images non versionnées.
- **APTOS 2019 Blindness Detection** (Asia Pacific Tele-Ophthalmology
  Society, Aravind Eye Hospital) : données de compétition Kaggle, utilisées
  seulement comme jeu de validation externe, dans un notebook Kaggle, après
  acceptation du règlement de la compétition. Ni les images ni les
  embeddings ni les étiquettes ne sont versionnés ; seules des métriques
  agrégées le sont (`results/external_aptos.json`).
- **EyePACS** (compétition Kaggle « Diabetic Retinopathy Detection », 2015,
  California Healthcare Foundation / EyePACS) : même usage, seconde
  validation externe ; échantillon de patients extrait dans un notebook
  Colab après acceptation du règlement. Rien n'est versionné hors des
  métriques agrégées.
