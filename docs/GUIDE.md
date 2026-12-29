# Guide d'utilisation

Détail de tout ce que le [README](../README.md) résume : installation, données,
exécution, explicabilité, tests et points d'attention techniques.

Le guide est réparti en pages courtes :

| Page | Contenu |
|---|---|
| [Installation et poste de travail](guide/installation.md) | Installation, poids RETFound, Windows 11, reprise sur un autre ordinateur, contrôle des images avant confirmation, tests, points techniques |
| [Données](guide/donnees.md) | RFMiD, ODIR-5K et préparation |
| [Entraînement et notebooks](guide/entrainement.md) | Baseline, diagnostic d'exposition, comparaison de variantes, Colab, prétraitement `crop-mask`, clonage des notebooks et traçabilité |
| [Validations externes et confirmations](guide/validations.md) | APTOS 2019, fine-tuning de RETFound, RETFound-Green et EyePACS, DDR, localisation IDRiD, dépistage de décembre (FDR26, Jichi, K1, MMRDR, SUSTech-SYSU, Paraguay) |
| [Prédiction et explicabilité](guide/prediction.md) | `predict.py`, format de sortie, démo locale (`demo.py`), Grad-CAM, contrôle par occlusion |

Index des scripts par thème : [scripts/README.md](../scripts/README.md). Index des
résultats et des têtes (servi, actuel, historique) : [results/README.md](../results/README.md).
Têtes servies et ajout d'une modalité : [MODULARITE.md](MODULARITE.md).
