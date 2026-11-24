# Données

Jeux de données utilisés et leur préparation. Retour au [guide](../GUIDE.md).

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
