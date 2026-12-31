# Validations externes et confirmations

APTOS 2019, fine-tuning de RETFound, RETFound-Green, DDR, localisation sur IDRiD, puis dépistage de décembre (FDR26, Jichi, K1, bases jamais lues). Retour au [guide](../GUIDE.md).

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

## Dépistage de décembre : FDR26, Jichi, K1 et bases jamais lues

Chaque script porte son plan en docstring (`docs/plans/`) et s'exécute une seule fois sur CPU,
sauf mention ; les résultats agrégés vont dans `results/`, les scores par image restent en local.

| Analyse | Script | Plan | Résultat |
|---|---|---|---|
| FDR26 (Maroc) : validation externe de V, puis seuil recalé sur une moitié des patients | `confirmation_fdr26.py`, `adaptation_fdr26.py` | [fdr26](../plans/fdr26.md), [adaptation](../plans/adaptation_fdr26.md) | `results/confirmation_fdr26.json` |
| Jichi (Japon) : généralisation, seuil et calibration locaux | `jichi.py` | [jichi](../plans/jichi.md) | `results/jichi.json` |
| Entraînement de K1 (GPU, Kaggle) | `notebooks/kaggle_modele_classique.ipynb`, `modele_classique.py`, puis `save_k1_head.py` | [valeur ajoutée](../plans/valeur_ajoutee.md) | `third_party/k1/` (hors dépôt), `heads/dr_screening_k1_head.pt` |
| G, RETFound-Green entièrement adapté (GPU, Kaggle) | `notebooks/kaggle_green_adapte.ipynb`, `green_adapte.py` | [adaptation Green](../plans/adaptation_green.md) | `results/green_etape1.json`, `results/green_etape2_mmrdr.json` |
| K1 comme dépistage sur MMRDR et Jichi | `k1_depistage.py` | [K1 dépistage](../plans/k1_depistage.md) | `results/k1_depistage.json` |
| SUSTech-SYSU, jamais lue | `k1_sustech.py` | ajout du 24 déc. au plan K1 | `results/k1_sustech.json` |
| Paraguay, jamais lue ; seuils recalés ; comparaison appariée | `k1_paraguay.py`, `k1_paraguay_seuil_local.py`, `k1_paraguay_apparie.py` | [Paraguay](../plans/k1_paraguay.md), [seuil local](../plans/k1_paraguay_seuil_local.md) | `results/k1_paraguay*.json` |
| Décision par patient (règle B) | `k1_par_patient.py` | [par patient](../plans/k1_par_patient.md) | `results/dr_screening_patient_k1.json` |
| Repère « à adresser » (grade ≥ 2) | `k1_a_adresser.py`, `save_k1_referable.py` | [à adresser](../plans/k1_a_adresser.md) | `results/k1_a_adresser.json` |
| Calibration de K1 | `k1_calibration.py` | [calibration](../plans/k1_calibration.md) | `results/k1_calibration.json` |

Avant chacune, lancer le contrôle des images de la page d'installation
([contrôle obligatoire](installation.md#contrôle-des-images-avant-une-analyse-de-confirmation-obligatoire)).
