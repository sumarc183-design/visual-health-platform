# Index des résultats et des têtes

Tri des fichiers suivis dans `results/` et `heads/` (24 nov. 2026, complété le 31 déc.). Aucun fichier n'a été
déplacé ni supprimé : les scripts, les tests et la documentation y renvoient par leur nom.
Le script qui produit chaque fichier est listé dans [scripts/README.md](../scripts/README.md).

Statut : **servi** = lu par `predict.py` ; **actuel** = résultat cité comme référence dans la
documentation ; **historique** = étape dépassée, gardée pour la traçabilité (un résultat plus
récent le remplace).

Hors Git (règle du dépôt) : caches d'embeddings, `green_predictions_*.npz`, étiquettes et
identifiants APTOS/EyePACS, `dermatology_isic2019.npz`.

## Servi par `predict.py`

| Fichier | Rôle |
|---|---|
| `heads/rfmid_green_head.pt`, `decision_rfmid_green.json` | Tête rétine par défaut (RETFound-Green, RFMiD) et ses seuils |
| `heads/dr_screening_k1_head.pt`, `decision_dr_screening_k1.json` | Dépistage RD (`--dr-screening`), K1, depuis le 29 déc. ; poids du réseau hors dépôt (`third_party/k1/`) |
| `decision_dr_screening_k1_referable.json` | Repère exploratoire « à adresser » (grade ≥ 2) de K1 |
| `dr_screening_patient_k1.json` | Règle par patient de K1 (`--patient-eyes`) |
| `heads/dr_screening_green_head.pt`, `decision_dr_screening.json`, `dr_screening_patient.json` | V, dépistage servi jusqu'au 29 déc., gardé comme comparateur (`--head`) |
| `heads/glaucoma_retfound_head.pt`, `decision_glaucoma.json` (hors dépôt) | Glaucome (`--glaucoma`), démonstration locale : la tête n'est pas distribuée et se construit sur le poste (`scripts/save_glaucoma_head.py`) |
| `heads/isic2019_panderm_head.pt`, `decision_isic2019_panderm.json` | Tête peau P (`--skin`) |
| `heads/modality_router_v2.pt`, `modality_router_v2.json` | Routeur de modalité |
| `quality_calibration.json`, `skin_quality_calibration.json` | Seuils de flou (fond d'œil, peau) |
| `heads/odir_crop-mask_head.pt`, `decision_odir.json` | Tête ODIR, servie sur demande (`--head`) |
| `heads/lesions_green_cells_v2.pt` | Carte des lésions de `--explain` depuis le 10 déc. (v1, `heads/lesions_green_cells.pt` : référence des analyses publiées) |

**Vérifier l'empreinte du plancher v1** : `carte_lesions_v1_v2_fdr26.json` a enregistré celle du fichier
Windows (fins de ligne CRLF). Git le garde en LF : convertir en CRLF avant de comparer. Les prochains
passages uniques utilisent `src/eval/single_run.py`, qui écrit toujours en LF.

## Rétine

| Fichier | Statut |
|---|---|
| `green_analysis*.json`, `retfound_384_vs_224.json`, `pred_rfmid_green_*.npz`, `operating_points_rfmid_green.json` | actuel (choix de Green) |
| `confirmation_ddr.json`, `confirmation_messidor2.json`, `confirmation_idrid.json`, `confirmation_deepdrid.json` | actuel |
| `dr_screening_sensitivity.json`, `dr_screening_specificity.json` | actuel |
| `external_aptos.json`, `external_eyepacs.json`, `aptos_device_check.json`, `device_recalibration.json`, `domain_remedies.json`, `site_adaptation_aptos.json` | actuel (biais d'appareil) |
| `messidor_format_check.json`, `ddr_resolution.json`, `robustness_checks.json`, `cache_sources_check.json` | actuel (contrôles) |
| `finetune/`, `finetune_eyepacs/`, `finetune_analysis.json`, `finetune_eyepacs_analysis.json` | actuel (fine-tuning écarté) |
| `sweep_head_rfmid.json`, `sweep_head_odir.json`, `compare_*_val.json` | actuel (réglage de la tête) |
| `decision_rfmid.json`, `operating_points_odir_crop-mask*.json` | actuel (RETFound) |
| `results_rfmid*.json/.txt`, `results_odir*.json/.txt`, `pred_rfmid_{none,crop-mask}_*.npz`, `pred_odir_*.npz` | historique : baselines RETFound d'origine (avant Green) |
| `heads/rfmid_head.pt`, `heads/rfmid_none_head.pt`, `heads/rfmid_crop-mask_head.pt`, `heads/odir_head.pt`, `heads/odir_none_head.pt` | historique : têtes RETFound des baselines (exemples du guide) |

## Peau

| Fichier | Statut |
|---|---|
| `panderm_external.json`, `panderm_derm12345.json`, `panderm_p_thresholds.json`, `panderm_inputs.json` | actuel (tête P) |
| `dermatology_isic2019.json`, `isic2020_external.json`, `skin_aspect_control.json`, `pad_ufes20_skin.json` | actuel |
| `skin_transfer_milk10k.json`, `skin_transfer_labeled.json`, `slice3d_feasibility.json` | actuel (pistes non retenues) |
| `heads/isic2019_dinov2b_head.pt`, `decision_isic2019_dinov2b.json` | historique : ancienne tête peau DINOv2-B (référence) |

## Qualité d'image

| Fichier | Statut |
|---|---|
| `quality_deepdrid_detector.json`, `quality_deepdrid_threshold.json`, `quality_deepdrid_grouped_ci.json`, `quality_backbone_comparison.json` | actuel (détecteur DeepDRiD) |
| `quality_ddr_validation.json`, `quality_ddr_second_reading.json`, `quality_ddr_review_sample.csv` | actuel (validation DDR) |
| `quality_exposure_diagnostics.json`, `quality_real_defects.json`, `quality_real_detector.json`, `quality_learned_detector.json` | actuel (pistes sans gain) |
| `quality_learned_detector_initial.json` | historique : premier rapport, avant les corrections de l'audit du 9 nov. (remplacé par `quality_learned_detector.json`) |

## Routeur de modalité

| Fichier | Statut |
|---|---|
| `modality_router_*_stress.json` | actuel (tests de résistance) |
| `heads/modality_router.pt`, `modality_router.json` | historique : premier protocole, remplacé par la v2 |

## Localisation et explicabilité

| Fichier | Statut |
|---|---|
| `localization_idrid.json`, `localization_predictions.npz`, `localization/`, `localization_examples.png`, `predict_check_explain.json` | actuel (`--explain`) |
| `occlusion_*.json/.png`, `occlusion_population_odir.json` | actuel (contrôle par occlusion) |
| `gradcam_*.png` | historique : Grad-CAM écarté au profit de l'occlusion |
| `predict_check_odir.json`, `predict_check_rfmid_green.json`, `predict_examples_odir.json` | actuel (contrôles de `predict.py`) |

## Ajouts depuis le 24 novembre

Chaque fichier est cité, avec son plan, dans [RESULTATS.md](../docs/RESULTATS.md) ; le plan est
dans `docs/plans/` sous le même nom ou presque.

| Fichier | Statut |
|---|---|
| `k1_depistage.json`, `k1_sustech.json`, `k1_paraguay.json`, `k1_paraguay_seuil_local.json`, `k1_paraguay_apparie.json`, `k1_a_adresser.json`, `k1_calibration.json` | actuel (K1, dépistage servi) |
| `valeur_ajoutee.json`, `valeur_ajoutee_reglages.json`, `comparaison_existant.json`, `baseline_generalist_retina.json`, `tete_riche.json`, `green_etape1.json`, `green_etape2_mmrdr.json` | actuel (face à l'existant, pistes de réduction des fausses alertes) |
| `confirmation_fdr26.json`, `adaptation_fdr26.json`, `jichi.json`, `depistage_multi_sites.json`, `doublons_confirmations_retine.json`, `doublons_inter_bases.json`, `recalibration_site.json`, `recalibration_isotonique.json`, `confidence_band.json` | actuel (V : sites externes, doublons, calibration) |
| `cartes_explain.json`, `cartes_explain_tjdr.json`, `localisation_externe.json`, `occlusion_externe.json`, `carte_lesions_*.json` | actuel (localisation, cartes v1 et v2) |
| `glaucoma_head.json`, `glaucoma_duplicates.json`, `adaptation_papila.json`, `glaucome_hygd.json`, `glaucome_v2_selection.json`, `glaucome_v2_chaksu.json` | actuel (glaucome) |
| `valeur_ajoutee_peau.json`, `valeur_ajoutee_peau_kp1.json`, `valeur_ajoutee_peau_isic_inedit.json`, `baseline_skin_profile.json`, `photos_cliniques_pad.json`, `photos_cliniques_ddi.json`, `tete_photo.json`, `tete_photo_multisources.json`, `routeur_photos_peau.json`, `subgroup_performance.json`, `skin_review*.json/.csv` | actuel (peau) |
| `socle_check.json`, `quality_warning_check.json`, `modality_router_*_stress.json` | actuel (contrôles du socle) |
