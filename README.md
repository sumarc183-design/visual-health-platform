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
**Pas un dispositif médical, sans validation clinique.** Code © Marc Su, tous droits réservés
([LICENSE](LICENSE)) ; usage commercial des modèles et des données de tiers accordé par leurs
auteurs le 23 décembre 2026 ([DROITS_DONNEES.md](docs/DROITS_DONNEES.md)).

> *In English:* a research tool for retinal fundus photographs and dermoscopy images, built on
> frozen public foundation models with small linear heads. Analysis plans are fixed before
> computation and results are published even when they fail. On Japanese data, a conventional
> network fully retrained on public images ranked patients better than our screening head
> (AUROC 0.906 vs 0.803), and our specificity is well below that of authorised products. Not a
> medical device. Code © Marc Su, all rights reserved; commercial use of third-party models and
> data granted by their authors on 23 December 2026. Summary for partners: [PARTNERS.md](docs/PARTNERS.md).

## En bref

État au 24 décembre 2026 (version 1.6.0 et ajouts suivants, voir le [CHANGELOG](CHANGELOG.md)).

| Usage | Ce qui est mesuré | Lecture |
|---|---|---|
| **Dépistage de la rétinopathie diabétique** (`--dr-screening`) | Repère 83 à 95 % des rétinopathies sur trois bases externes (Messidor-2, DeepDRiD, IDRiD) ; spécificité par image 0,41 à 0,49 | Une image saine sur deux donne une fausse alerte |
| Même dépistage, nouveaux sites | Sensibilité 0,621 au Maroc (FDR26), 0,758 au Japon (Jichi), critère non atteint ; seuil recalé au Maroc : 0,874 sur l'autre moitié des patients | Le seuil se vérifie et se recale sur chaque site |
| **Peau, aide en dermoscopie** (`--skin`) | AUROC du mélanome 0,947 sur DERM12345 (Turquie) ; 0,811 sur ISIC 2020, sous le critère | Dermoscopie seulement : sur photos de smartphone, 0,594 |
| **Glaucome** (`--glaucoma`, démonstration locale) | AUROC 0,849 sur ODIR (critère atteint) ; 0,764 sur HYGD et 0,650 sur Chákṣu | Ne se transpose pas d'un site à l'autre |
| Multi-pathologies (RFMiD, ODIR) | AUROC macro 0,846 et 0,848 | Test interne (même cohorte) |

**Face à l'existant : aucune supériorité démontrée.** Sur Jichi, un réseau classique réentraîné
sur des données publiques classe mieux les patients (AUROC 0,906 contre 0,803) et donne
22 fausses alertes pour 100 examens à sensibilité 0,90, contre 38. Les systèmes autorisés
(IDx-DR, EyeArt, Medios) publient une spécificité de 0,85 à 0,91, contre 0,43 à 0,62 ici (une
étude indépendante trouve 0,689 pour IDx-DR, voir le [contexte](docs/CONTEXTE.md)). Le socle
apporte la modularité (plusieurs maladies sur une même chaîne) et la transparence des résultats,
pas une meilleure précision. Pour réduire les fausses alertes, une tête plus riche sur le même
modèle figé a été essayée le 22 décembre : gain négligeable (+0,002 d'AUROC), piste arrêtée
([plan et résultat](docs/plans/tete_riche.md)).

**RETFound-Green entièrement adapté (G, 23-24 décembre)** : mieux que le dépistage servi (étape 1 :
+0,035 d'AUROC en moyenne sur cinq bases déjà lues), mais sur MMRDR, base jamais lue, les deux
critères ne sont pas atteints : spécificité +0,095 au lieu de +0,10, et AUROC sous le modèle
classique (0,906 contre 0,954). Le dépistage servi ne change pas ([plan et
résultats](docs/plans/adaptation_green.md)).

**Moins de fausses alertes avec le modèle classique, seuil fixé d'avance (24 décembre).** Mesuré
comme un vrai dépistage (seuil fixé sur la validation EyePACS, comme le dépistage servi), K1 détecte
au moins autant et donne moins de fausses alertes sur trois bases : MMRDR (28,9 → 21,8 pour 100
images), Jichi (28,6 → 23,3 pour 100 examens) et SUSTech-SYSU, jamais lue (11,6 → 8,9, sensibilité
0,993 contre 0,978). Le servir à la place du dépistage actuel demande un accord ([plan et
résultats](docs/plans/k1_depistage.md)). **Sur une quatrième base, du Paraguay, jamais lue, c'est
l'inverse** : K1 détecte nettement mieux (0,977 contre 0,908) mais donne plus de fausses alertes
(21,7 contre 17,4) ; son seuil, comme celui du dépistage servi, est à vérifier sur chaque site
([Paraguay](docs/plans/k1_paraguay.md)). **Recalé sur place avec une centaine d'images annotées**
(même méthode pour les deux), K1 y donne 3,2 fausses alertes pour 100 contre 13,6, à sensibilité
égale (0,898 et 0,884) ([seuil local](docs/plans/k1_paraguay_seuil_local.md), adaptation locale).

**Peau, face au modèle classique (24 décembre).** PanDerm figé et un ConvNeXt-Tiny réentraîné sur
ISIC 2019 font jeu égal sur DERM12345 (AUROC du mélanome 0,947 contre 0,929, écart non démontré).
Pour démontrer l'avantage de PanDerm sur les fausses alertes vu sur cette base, une démonstration
sur 17 671 dermoscopies ISIC jamais lues (1 876 mélanomes) a été fixée d'avance : il ne se retrouve
pas (23,8 contre 24,9 fausses alertes pour 100 non-mélanomes, écart −1,0 [−4,0 ; +1,9] ; AUROC 0,915
contre 0,918). **Aucune valeur ajoutée démontrée** ([DERM12345](docs/plans/valeur_ajoutee_peau.md),
[démonstration](docs/plans/valeur_ajoutee_peau_isic_inedit.md)).

[![Occlusion de RETFound et de RETFound-Green comparée aux masques d'experts, sur quatre images tirées au hasard](results/localization_examples.png)](docs/RESULTATS.md#localisation-des-lésions)

*Quatre images IDRiD tirées au hasard : l'image, les masques d'experts, puis les zones dont le
masquage fait chuter le score de RETFound et de RETFound-Green.*

**Tous les résultats, avec leurs intervalles de confiance et leurs plans :
[docs/RESULTATS.md](docs/RESULTATS.md).** <a id="idrid-doublons"></a>IDRiD est compté sur
473 images, après retrait de 43 images communes avec l'entraînement
([détail](docs/RESULTATS.md#idrid-doublons)).

## Essayer

**Sans poids ni compte** : la suite de tests (images synthétiques) tourne sur un simple PC, et la
page de démo se charge ([installation](docs/guide/installation.md)).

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

**Ce dépôt (© 2026 Marc Su) est sous tous droits réservés ([LICENSE](LICENSE))** : il
peut être consulté, mais toute réutilisation, commerciale ou non, demande l'accord écrit de
l'auteur. Les deux fichiers adaptés de RETFound (`src/models/retfound_backbone.py`,
`src/models/pos_embed.py`) restent attribués à RETFound.

**Usage commercial** : le 23 décembre 2026, les auteurs et les organismes de tous les
modèles et de tous les jeux de données utilisés (RETFound, RETFound-Green, PanDerm, ISIC,
APTOS, EyePACS, DDR, AIROGS, Messidor-2, DDI, BRSET…) ont accordé l'usage commercial.
Les citations et l'interdiction de redistribuer les données restent dues. Détails :
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [DROITS_DONNEES.md](docs/DROITS_DONNEES.md).
Les poids de RETFound-Green ne sont pas distribués ici. Pour citer ce travail :
[CITATION.cff](CITATION.cff).

Projet de recherche, pas un dispositif médical.
