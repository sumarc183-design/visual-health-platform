# Visual Health Platform

[![CI](https://github.com/sumarc183-design/visual-health-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/sumarc183-design/visual-health-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://docs.astral.sh/ruff/)
[![Licence : tous droits réservés](https://img.shields.io/badge/licence-tous%20droits%20r%C3%A9serv%C3%A9s-lightgrey)](LICENSE)
[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sumarc183-design/visual-health-platform/blob/main/notebooks/colab_baseline_retfound.ipynb)

Outil de recherche qui analyse des **photos de fond d'œil** et des **images de dermoscopie** avec
des modèles de fondation publics, gardés figés
([RETFound](https://github.com/rmaphoh/RETFound_MAE),
[RETFound-Green](https://github.com/justinengelmann/RETFound_Green),
[PanDerm](https://github.com/SiyuanYan1/PanDerm)). Chaque résultat suit un plan fixé avant le
calcul, et il est publié même quand le critère n'est pas atteint.
**Pas un dispositif médical, sans validation clinique.**

**Accès rapide** : [résultats](docs/RESULTATS.md) · [essayer](#essayer) ·
[fiche partenaires (EN)](docs/PARTNERS.md) · [valeur commerciale](docs/VALEUR_COMMERCIALE.md)

> *In English:* a research tool for retinal fundus photographs and dermoscopy images, built on
> frozen public foundation models with small linear heads. Analysis plans are fixed before
> computation and results are published even when they fail. Against conventional networks
> retrained on public images, the foundation models do no better: on Japanese data a conventional
> network ranked patients better (AUROC 0.906 vs 0.803), and on 17,671 unseen ISIC dermoscopy
> images the difference in false alarms was inconclusive (23.8 vs 24.9 per 100 non-melanomas).
> The conventional retinal network gives fewer false alarms on three of four sites with a
> pre-set threshold, and the threshold must be checked on each site. Not a medical device.

## En bref

État au 24 décembre 2026 (version 1.6.0 et ajouts suivants, voir le [CHANGELOG](CHANGELOG.md)).

| Usage | Ce qui est mesuré | Lecture |
|---|---|---|
| **Dépistage de la rétinopathie diabétique** (`--dr-screening`) | Repère 83 à 95 % des rétinopathies sur trois bases externes (Messidor-2, DeepDRiD, IDRiD) ; spécificité par image 0,41 à 0,49 | Une image saine sur deux donne une fausse alerte |
| Même dépistage, nouveaux sites | Sensibilité 0,621 au Maroc (FDR26), 0,758 au Japon (Jichi), critère non atteint ; seuil recalé au Maroc : 0,874 sur l'autre moitié des patients | Le seuil se vérifie et se recale sur chaque site |
| **Peau, aide en dermoscopie** (`--skin`) | AUROC du mélanome 0,947 sur DERM12345 (Turquie) ; 0,811 sur ISIC 2020, sous le critère | Dermoscopie seulement : sur photos de smartphone, 0,594 |
| **Glaucome** (`--glaucoma`, démonstration locale) | AUROC 0,849 sur ODIR (critère atteint) ; 0,764 sur HYGD et 0,650 sur Chákṣu | Ne se transpose pas d'un site à l'autre |
| Multi-pathologies (RFMiD, ODIR) | AUROC macro 0,846 et 0,848 | Test interne (même cohorte) |

### Face à l'existant : aucune supériorité démontrée

Le modèle de fondation fait au mieux aussi bien qu'un réseau classique (ConvNeXt-Tiny) réentraîné
sur des données publiques, pas mieux. Chaque ligne suit un plan fixé avant le calcul.

| Question | Résultat | Plan |
|---|---|---|
| Rétine, Jichi (Japon) | Le réseau classique classe mieux les patients : AUROC 0,906 contre 0,803 ; 22 fausses alertes pour 100 examens contre 38, à sensibilité 0,90 (seuil choisi sur la moitié « test » pour comparer, pas le seuil servi) | [valeur ajoutée](docs/plans/valeur_ajoutee.md) |
| Tête plus riche sur le même modèle figé (22 déc.) | +0,002 d'AUROC : piste arrêtée | [tête riche](docs/plans/tete_riche.md) |
| RETFound-Green entièrement adapté (23-24 déc.) | +0,035 d'AUROC sur cinq bases déjà lues ; sur MMRDR, jamais lue, critères non atteints (spécificité +0,095 au lieu de +0,10 ; AUROC 0,906 contre 0,954 au modèle classique) | [adaptation](docs/plans/adaptation_green.md) |
| Réseau classique, seuil fixé d'avance (24 déc.) | Fausses alertes, modèle servi puis réseau classique : MMRDR 28,9 et 21,8 pour 100 images, Jichi 28,6 et 23,3 pour 100 examens, SUSTech-SYSU 11,6 et 8,9 pour 100 images. Au Paraguay (1 437 images), l'inverse : 17,4 et 21,7 pour 100 images, avec moins de cas ratés (4,7 et 1,2 pour 100). Seuils recalés sur place, mesurés sur une autre population (les 719 images de la moitié « test ») : 13,6 et 3,2 | [K1](docs/plans/k1_depistage.md), [Paraguay](docs/plans/k1_paraguay.md), [seuil local](docs/plans/k1_paraguay_seuil_local.md) |
| Peau, 17 671 dermoscopies ISIC jamais lues (24 déc.) | PanDerm 23,8 fausses alertes pour 100 non-mélanomes, réseau classique 24,9 : écart −1,0 [−4,0 ; +1,9], non démontré ; AUROC du mélanome 0,915 contre 0,918 | [démonstration](docs/plans/valeur_ajoutee_peau_isic_inedit.md) |

Les systèmes autorisés (IDx-DR, EyeArt, Medios) publient une spécificité de 0,85 à 0,91, contre
0,43 à 0,62 ici (une étude indépendante trouve 0,689 pour IDx-DR, voir le
[contexte](docs/CONTEXTE.md)). Le socle apporte la modularité (plusieurs maladies sur une même
chaîne) et la transparence des résultats, pas une meilleure précision. Servir le réseau classique
à la place du dépistage actuel demande un accord.

[![Occlusion de RETFound et de RETFound-Green comparée aux masques d'experts, sur quatre images tirées au hasard](results/localization_examples.png)](docs/RESULTATS.md#localisation-des-lésions)

*Quatre images IDRiD tirées au hasard : l'image, les masques d'experts, puis les zones dont le
masquage fait chuter le score de RETFound et de RETFound-Green.*

**Tous les résultats, avec leurs intervalles de confiance et leurs plans :
[docs/RESULTATS.md](docs/RESULTATS.md).** <a id="idrid-doublons"></a>IDRiD est compté sur
473 images, après retrait de 43 images communes avec l'entraînement
([détail](docs/RESULTATS.md#idrid-doublons)).

## Essayer

**Sans poids ni compte** : la suite de tests (images synthétiques) tourne sur un simple PC
([installation](docs/guide/installation.md)). La démo demande les poids : sans eux, `demo.py` dit
lesquels manquent et s'arrête.

**Avec les poids des modèles** (non inclus, licences de leurs auteurs, à placer sous
`third_party/` ; les têtes et les seuils sont dans Git) :

```bash
python predict.py mon_fond_d_oeil.jpg --dr-screening            # dépistage de la rétinopathie
python predict.py og.jpg od.jpg --dr-screening --patient-eyes G D  # décision par patient (deux yeux)
python predict.py ma_dermoscopie.jpg --skin --dermoscopie        # peau, dermoscopie seulement
python demo.py                                                  # démo locale : http://127.0.0.1:8765
```

![La démo locale : choix de l'usage, de l'image et des options, puis la décision du modèle avec ses avertissements](docs/images/demo.png)

*La démo locale sur une image de test IDRiD (rétinopathie de grade 4), résultat calculé sur ce PC.
Image : IDRiD, Porwal et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), réduite.*

**Sur un nouveau site**, recaler les probabilités sur ses patients annotés (au moins 50) ; les
décisions ne changent pas :

```bash
python scripts/recaler_site.py --predictions site/pred.json --labels site/etiquettes.csv \
    --site "Centre X" --out site/recalage.json
python predict.py mon_fond_d_oeil.jpg --dr-screening --site-calibration site/recalage.json
```

**Reproduction dans Colab** (accès Hugging Face et plusieurs Go de poids) : le
[notebook Colab](https://colab.research.google.com/github/sumarc183-design/visual-health-platform/blob/main/notebooks/colab_baseline_retfound.ipynb),
sur GPU T4, avec `HF_TOKEN` dans les Secrets Colab.

Options, formats de sortie et entraînement des têtes : [guide d'utilisation](docs/GUIDE.md).

## Limites

- Projet de recherche, sans validation clinique : les décisions ne sont pas un diagnostic.
- Les seuils choisis sur une base se transfèrent mal à une autre, et le score n'est pas une
  probabilité sur un nouveau site sans recalage.
- Trop de fausses alertes pour un usage de dépistage en l'état.
- Peau : validé en dermoscopie seulement ; mélanome moins bien classé chez les moins de 40 ans et
  sur peau plus foncée ([sous-groupes](docs/plans/sous_groupes_phototypes.md)).
- La carte des lésions de `--explain` est approximative (cases, pas contours) : une carte sans
  couleur ne veut pas dire œil sain.

Détail des limites : [carte du modèle](docs/MODEL_CARD.md) et [résultats](docs/RESULTATS.md).

## Parcours d'une image

```mermaid
flowchart LR
    A[Image] --> B[Contrôle qualité]
    B --> C[Contrôle du type d'image]
    C --> D[Modèle de fondation figé<br/>RETFound-Green ou PanDerm]
    D --> E[Tête linéaire]
    E --> F[Seuils par maladie]
    F --> G[Résultat de recherche<br/>avec avertissements]
```

## Structure

```
run_baseline.py         entraînement d'une tête : contrôle qualité -> RETFound -> tête -> AUROC
predict.py              prédiction sur une image nouvelle (RETFound, RETFound-Green ; peau : PanDerm)
src/pipeline/           contrôle qualité, identification de modalité, inférence
src/data/               RFMiD, ODIR, APTOS, EyePACS, IDRiD, prétraitement crop-mask
src/models/             RETFound, RETFound-Green, fine-tuning, tête, cache d'embeddings
src/explainability/     occlusion, localisation, Grad-CAM
src/eval/               métriques, décisions, doublons, provenance des runs
scripts/                validations externes, analyses, poids, données
notebooks/              notebooks Google Colab et Kaggle (parties GPU)
tests/                  tests unitaires, bout-en-bout synthétique, données réelles
results/                résultats des runs, archivés
configs/                hyperparamètres de référence (non lus par les scripts)
docs/                   guide, carte du modèle, roadmap, cas d'usage
```

## Documentation

Index complet, par thème : [docs/README.md](docs/README.md).

| Document | Contenu |
|---|---|
| [RESULTATS.md](docs/RESULTATS.md) | Tous les résultats, intervalles de confiance, plans et limites |
| [GUIDE.md](docs/GUIDE.md) | Installation, poids, données, exécution, validations externes, tests |
| [MODULARITE.md](docs/MODULARITE.md) | Registre des têtes servies, ajouter une tête ou une modalité |
| [DEFINITIONS_ETIQUETTES.md](docs/DEFINITIONS_ETIQUETTES.md) | Ce que chaque base appelle rétinopathie, non gradable ou mélanome |
| [plans/](docs/plans/) | Plans d'analyse proposés, fixés avant calcul |
| [MODEL_CARD.md](docs/MODEL_CARD.md) | Usage prévu, données, métriques, limites |
| [ROADMAP.md](docs/ROADMAP.md) | Jalons J30 / J60 / J90 |
| [USE_CASES.md](docs/USE_CASES.md) | Arbitrage entre fond d'œil, dermatologie et TSA |
| [CONFIANCE.md](docs/CONFIANCE.md) | Score de confiance : cas manqués et fausses alertes pour 1 000 images (yeux), par maladie et par sensibilité visée |
| [MODALITE.md](docs/MODALITE.md) | Routeur de modalité : fond d'œil, dermoscopie ou inconnu ; 998/1 000 images bien routées sur d'autres sources, un critère non atteint |
| [DERMATOLOGIE.md](docs/DERMATOLOGIE.md) | Seconde indication : plan fixé avant le run et résultats ISIC 2019 ; gain d'AUROC macro de PanDerm sur DINOv2-L de +0,037 [+0,030 ; +0,043] |
| [DROITS_DONNEES.md](docs/DROITS_DONNEES.md) | Licences des modèles et des données, points à trancher pour un usage en entreprise |
| [PARTNERS.md](docs/PARTNERS.md) | Fiche en anglais pour les partenaires de recherche : méthode, résultats, limites, ce qu'une collaboration demande |
| [VALEUR_COMMERCIALE.md](docs/VALEUR_COMMERCIALE.md) | Valeur commerciale du dépistage : résultats face à l'existant, ce qu'on peut proposer, ce qui manque |
| [PILOTE_PARTENAIRE.md](docs/PILOTE_PARTENAIRE.md) | Proposition de pilote, cibles partenaires, budget indicatif et critères de décision |
| [ADAPTATION_SITE.md](docs/ADAPTATION_SITE.md) | Adapter l'outil à un nouveau site : seuils à vérifier, données à fournir, temps de calcul mesurés |
| [CONTEXTE.md](docs/CONTEXTE.md) | Besoin, produits existants, cadre réglementaire et positionnement (sources datées) |
| [GLOSSAIRE.md](docs/GLOSSAIRE.md) | Termes médicaux et techniques expliqués aux non-spécialistes |
| [CHANGELOG.md](CHANGELOG.md) | Historique des versions |

## Licences et attributions

Code © 2026 Marc Su, tous droits réservés ([LICENSE](LICENSE)) ; les deux fichiers adaptés de
RETFound (`src/models/retfound_backbone.py`, `src/models/pos_embed.py`) restent attribués à
RETFound. Modèles et données de tiers, citations dues : [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md),
[DROITS_DONNEES.md](docs/DROITS_DONNEES.md). Les poids des modèles ne sont pas distribués ici.
Pour citer ce travail : [CITATION.cff](CITATION.cff).
