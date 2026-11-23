# Index des scripts

Classement par thème. Chaque script décrit son plan, ses entrées et ses sorties dans sa
docstring (`python scripts/<nom>.py --help`). Le point d'entrée de l'entraînement de base
est `run_baseline.py` (racine) ; celui de la prédiction, `predict.py` (racine).

Statut : **servi** = produit un artefact utilisé par `predict.py` ; **étude** = résultat
cité dans la doc (`results/`) ; **outil** = données, caches, contrôles.

## Données, poids et caches (outils)

| Script | Rôle |
|---|---|
| `download_rfmid_odir.py` | RFMiD et ODIR-5K dans `data/raw/` |
| `download_isic.py` | Sous-ensemble ISIC par l'API officielle |
| `download_retfound_checkpoint.py`, `setup_retfound.sh` | Poids RETFound (Hugging Face) |
| `generate_synthetic_fundus_dataset.py` | Jeu synthétique pour les tests |
| `extract_embeddings.py` | Embeddings d'un jeu dans le cache |
| `verify_cache_sources.py` | Empreintes des images source des caches, avant toute confirmation |
| `adopt_skin_transform.py` | Adoption de la transformation peau par les caches ISIC 2019 historiques |
| `run_manifest.py` | Manifeste ajouté au zip de sortie d'un notebook |
| `compare_predictions.py` | Différence d'AUROC appariée entre deux runs |
| `decision_metrics.py` | Seuils de décision et calibration (`results/decision_*.json`) |

## Rétine : modèles et confirmations

| Script | Rôle | Statut |
|---|---|---|
| `train_green_head.py` | Tête RFMiD sur RETFound-Green | servi |
| `save_dr_screening_head.py` | Tête « dépistage RD » et son seuil | servi |
| `sweep_head.py` | Balayage des réglages de la tête linéaire | étude |
| `green_analysis.py` | RETFound-Green contre RETFound | étude |
| `finetune_retfound.py`, `finetune_analysis.py` | Fine-tuning partiel de RETFound (GPU) et comparaison | étude |
| `external_validation.py` | Validation externe APTOS 2019 et EyePACS | étude |
| `confirmation_ddr.py` | Confirmation sur DDR (dans le pré-entraînement de Green) | étude |
| `confirmation_external.py` | Confirmation sur Messidor-2 et IDRiD | étude |
| `confirmation_deepdrid.py` | Troisième confirmation, DeepDRiD | étude |
| `messidor_format_check.py`, `ddr_resolution.py` | Contrôles de format et de résolution | étude |
| `dr_screening_sensitivity.py`, `dr_screening_specificity.py` | Réglage du dépistage RD | étude |
| `operating_points.py`, `operating_points_grouped_ci.py` | Compromis manqués / fausses alertes par maladie | étude |
| `robustness_checks.py` | Contrôles de robustesse (fonctions reprises par d'autres scripts) | étude |
| `aptos_device_check.py`, `device_recalibration.py`, `domain_remedies.py`, `site_adaptation.py` | Biais d'appareil et transfert entre sites | étude |

## Peau

| Script | Rôle | Statut |
|---|---|---|
| `save_panderm_skin_head.py` | Tête peau servie P (PanDerm) et ses seuils | servi |
| `save_skin_head.py`, `skin_decision_thresholds.py` | Ancienne tête DINOv2-B et ses seuils (référence) | étude |
| `dermatology_analysis.py` | ISIC 2019 : modèle spécialisé contre généralistes | étude |
| `isic2020_external.py`, `skin_aspect_control.py` | Validation externe ISIC 2020 et contrôle du format | étude |
| `skin_transfer_milk10k.py`, `skin_transfer_labeled.py` | Transfert vers MILK10k | étude |
| `pad_ufes20_skin.py` | Photos de smartphone (PAD-UFES-20) | étude |
| `panderm_external.py`, `panderm_derm12345.py`, `panderm_p_thresholds.py` | Tête PanDerm : validation externe et seuils | étude |
| `panderm_snapshot.py` | Instantané et contrôle des entrées des études PanDerm | outil |
| `slice3d_feasibility.py` | Faisabilité SLICE-3D | étude |
| `calibrate_skin_quality.py` | Seuil de flou pour la peau | servi |

## Qualité d'image

| Script | Rôle | Statut |
|---|---|---|
| `calibrate_quality.py` | Seuil de flou du contrôle actuel (fonds d'œil) | servi |
| `quality_exposure_diagnostics.py`, `quality_real_defects.py` | Diagnostic d'exposition, défauts réels d'ODIR | étude |
| `quality_learned_detector.py`, `quality_real_detector.py` | Détecteurs sur défauts simulés et réels (sans gain) | étude |
| `quality_deepdrid_detector.py`, `quality_deepdrid_threshold.py`, `quality_deepdrid_grouped_ci.py` | Détecteur DeepDRiD, seuil 0,989 et IC | étude |
| `quality_backbone_comparison.py` | DINOv2-B, Green ou RETFound pour la qualité | étude |
| `quality_ddr_embeddings.py`, `quality_ddr_validation.py`, `quality_ddr_second_reading.py` | Validation sur DDR et seconde lecture | étude |
| `quality_ddr_review_sample.py`, `quality_ddr_kaggle_extras.py`, `quality_ddr_review.py` | Relecture des images DDR (Kaggle puis local) | étude |

## Routeur de modalité

| Script | Rôle | Statut |
|---|---|---|
| `train_modality_router_v2.py` | Routeur servi (découpage par patient) | servi |
| `train_modality_router.py` | Premier protocole (référence) | étude |
| `modality_router_pathology_stress.py`, `modality_router_quality_stress.py`, `modality_router_skin_photo_stress.py` | Tests de résistance | étude |

## Localisation et explicabilité

| Script | Rôle | Statut |
|---|---|---|
| `localization_maps.py`, `localization_analysis.py` | Cartes d'occlusion contre les masques IDRiD | étude |
| `check_explain_reproduction.py` | `predict.py --explain` redonne les cartes de la mesure | outil |
| `occlusion_examples.py`, `occlusion_population.py`, `gradcam_examples.py` | Planches d'exemples (Grad-CAM écarté) | étude |
