# Visual Health Platform

[![CI](https://github.com/sumarc183-design/visual-health-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/sumarc183-design/visual-health-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://docs.astral.sh/ruff/)
[![Licence : tous droits réservés](https://img.shields.io/badge/licence-tous%20droits%20r%C3%A9serv%C3%A9s-lightgrey)](LICENSE)

**Version candidate 1.7.0rc1 · outil de recherche, pas un dispositif médical.**

Visual Health analyse des photos de fond d’œil et des dermoscopies sur un même socle :

- **rétinopathie diabétique** : K1, un réseau classique (ConvNeXt-Tiny) entièrement réentraîné,
  avec une carte des lésions probables calculée par RETFound-Green ;
- **peau** : PanDerm, en dermoscopie seulement ;
- **glaucome** : troisième indication, une tête apprise sur AIROGS et branchée sur le même socle
  sans toucher au code d'inférence, pour montrer la modularité.

Chaque analyse suit un plan fixé avant le calcul, et les résultats sont publiés même en échec.
K1 a remplacé le modèle de fondation figé (RETFound-Green, noté V dans les résultats) après
comparaison sur des bases jamais lues ; V reste le comparateur.

**Ce que nous proposons** : mesurer, sur les clichés d'un centre de dépistage, combien de cas K1
manquerait et ce que cela coûte en relecture. Au seuil recommandé, K1 repère 90,6 % à 99,3 % des
cas de rétinopathie sur quatre bases externes publiques, avec 8,9 à 23,3 fausses alertes pour 100,
sur un ordinateur sans carte graphique. [Fiche produit](docs/FICHE_PRODUIT.md).

**Accès rapide** : [fiche produit](docs/FICHE_PRODUIT.md) · [résultats](docs/RESULTATS.md) ·
[essayer](#essayer) · [guide](docs/GUIDE.md) · [fiche partenaires (EN)](docs/PARTNERS.md) ·
[valeur commerciale](docs/VALEUR_COMMERCIALE.md) · [contact](#contact)

> *In English:* Visual Health measures, on a screening centre's own images, how many cases of
> diabetic retinopathy its retrained network K1 would miss and how many healthy examinations it
> would send for review. At the recommended pre-set threshold, K1 detected 90.6% to 99.3% of cases
> on four external public datasets, with 8.9 to 23.3 false alerts per 100, on an ordinary computer
> without a graphics card. Analysis plans are fixed before computation and results are published
> even when they fail: frozen foundation models showed no advantage over this retrained network.
> Dermoscopy (PanDerm) and glaucoma run on the same pipeline. Research only, not a medical device.
> [Summary for partners](docs/PARTNERS.md).

## En bref

Résultats au 31 décembre 2026 · [historique des versions](CHANGELOG.md) ·
[protocole d’évaluation pour un site partenaire](docs/PILOTE_K1.md).

| Usage | Ce qui est mesuré | Lecture |
|---|---|---|
| **Toute rétinopathie, K1** (`--dr-screening`) | Au seuil recommandé (0,0452), sensibilité 0,91 à 0,99 ; moins de fausses alertes que V sur MMRDR, Jichi et SUSTech-SYSU, davantage au Paraguay | La performance dépend du site et de l’appareil |
| **Règle par patient K1** | DeepDRiD, 332 cas repérés sur 337 et 111 fausses alertes sur 163 patients indemnes | Deux yeux requis. Cohorte inédite encore nécessaire |
| **Score de K1** (calibration, 29 déc.) | Score brut calibré (erreur ≤ 0,05) sur 3 bases sur 6 ; un recalage par site l'améliore nettement sur 3 bases sur 5 | Affiché comme un score, pas comme une probabilité ([plan et résultat](docs/plans/k1_calibration.md)) |
| **V, RETFound-Green figé** (comparateur) | Sensibilité 0,621 au Maroc et 0,758 au Japon au seuil initial | Dépistage servi jusqu’à la version 1.6.0 |
| **Peau, aide en dermoscopie** (`--skin`) | AUROC du mélanome 0,947 sur DERM12345 (Turquie) ; 0,811 sur ISIC 2020, sous le critère | Dermoscopie seulement : sur photos de smartphone, AUROC « cancer » 0,594 |
| **Glaucome** (`--glaucoma`, tête locale non distribuée) | AUROC 0,849 sur ODIR (critère atteint) ; 0,764 sur HYGD et 0,650 sur Chákṣu | Ne se transpose pas d'un site à l'autre |
| Multi-pathologies (RFMiD, ODIR) | AUROC macro 0,846 et 0,848 | Test interne (même cohorte) |

### Face à l'existant : aucune supériorité démontrée

Sur les données étudiées, la comparaison avec un réseau classique réentraîné ne démontre
ni supériorité ni équivalence des modèles de fondation. Chaque ligne suit un plan fixé avant le calcul.

<details>
<summary>Voir les comparaisons par population, avec les plans d’analyse</summary>

| Question | Résultat | Plan |
|---|---|---|
| Rétine, Jichi (Japon) | Le réseau classique classe mieux les patients : AUROC 0,906 contre 0,803 ; 22 fausses alertes pour 100 examens contre 38, à sensibilité 0,90 (seuil choisi sur la moitié « test » pour comparer, pas le seuil servi) | [valeur ajoutée](docs/plans/valeur_ajoutee.md) |
| Tête plus riche sur le même modèle figé (22 déc.) | +0,002 d'AUROC : piste arrêtée | [tête riche](docs/plans/tete_riche.md) |
| RETFound-Green entièrement adapté (23-24 déc.) | +0,035 d'AUROC sur cinq bases déjà lues ; sur MMRDR, jamais lue, critères non atteints (spécificité +0,095 au lieu de +0,10 ; AUROC 0,906 contre 0,954 au modèle classique) | [adaptation](docs/plans/adaptation_green.md) |
| Réseau classique, seuil fixé d'avance (24 déc.) | Fausses alertes, V puis K1 : MMRDR 28,9 et 21,8 pour 100 images, Jichi 28,6 et 23,3 pour 100 examens, SUSTech-SYSU 11,6 et 8,9 pour 100 images. Au Paraguay (1 437 images), l'inverse : 17,4 et 21,7 pour 100 images, avec moins de cas ratés (4,7 et 1,2 pour 100). Seuils recalés sur 718 images du Paraguay, mesurés sur les 719 autres : 13,6 et 3,2 | [K1](docs/plans/k1_depistage.md), [Paraguay](docs/plans/k1_paraguay.md), [seuil local](docs/plans/k1_paraguay_seuil_local.md) |
| Peau, 17 671 dermoscopies ISIC jamais lues (24 déc.) | PanDerm 23,8 fausses alertes pour 100 non-mélanomes, réseau classique 24,9 : écart −1,0 [−4,0 ; +1,9], non démontré ; AUROC du mélanome 0,915 contre 0,918 | [démonstration](docs/plans/valeur_ajoutee_peau_isic_inedit.md) |

</details>

**Coût du recalage.** Sur les [mêmes 719 images du Paraguay](results/k1_paraguay_apparie.json),
K1 passe de 160 à 23 fausses alertes et de 6 à 37 cas manqués. Analyse exploratoire par image
sur une base déjà lue. Ce seuil local n'est pas recommandé : le seuil fixé d'avance manque le moins
de cas. Un seuil proposé reste inactif sans vérification sur un autre lot.

## Essayer

**Sans poids ni compte** : la suite de tests (images synthétiques) tourne sur un simple PC
([installation](docs/guide/installation.md)). La démo demande les poids : elle propose les usages dont les
poids sont installés ; sans aucun, `demo.py` dit lesquels manquent et s'arrête.

**Avec les poids des modèles** (non inclus, à placer sous `third_party/` ; les têtes et les seuils
sont dans Git). RETFound, RETFound-Green et PanDerm s'obtiennent auprès de leurs auteurs. Les poids
de K1 ne sont pas publiés : ils sont communiqués sur demande, pour une évaluation, en écrivant à
[sumarc183@gmail.com](mailto:sumarc183@gmail.com) ([installation](docs/guide/installation.md)) :

```bash
python predict.py mon_fond_d_oeil.jpg --dr-screening            # dépistage de la rétinopathie (K1)
python predict.py og.jpg od.jpg --dr-screening --patient-eyes G D  # toute rétinopathie par patient, deux yeux requis
python predict.py ma_dermoscopie.jpg --skin --dermoscopie        # peau, dermoscopie seulement
python demo.py                                                  # démo locale : http://127.0.0.1:8765
```

<a href="docs/images/demo.png"><img src="docs/images/demo.png" width="300" alt="Démo locale, choix du modèle et résultat de recherche avec ses avertissements"></a>

*Démo locale (version 1.7.0rc1) sur une image de test IDRiD, rétinopathie de grade 4 : K1 la signale « à examiner ».
Image : IDRiD, Porwal et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), réduite.*

**Sur un nouveau site**, conserver les fichiers hors du dépôt. **Seuil recommandé : le seuil fixé d'avance de K1 (0,0452).** Il est réglé pour manquer le moins de cas possible, au prix de fausses alertes (décision du 30 décembre 2026). Un seuil propre au site reste possible, mais il
n'est pas recommandé : il réduit les fausses alertes en manquant plus de cas. Il nécessite des
patients de validation distincts et des objectifs préétablis. Voir le [guide](docs/guide/prediction.md#probabilité-et-seuil-recalés-sur-un-site).
Le contrôle hors ligne `python -m src.pipeline.artifacts` vérifie les fichiers de la version candidate.

**Ligne de base RETFound dans Colab** (multi-pathologies, pas K1 ; accès Hugging Face et plusieurs Go de poids) : le
[notebook Colab](https://colab.research.google.com/github/sumarc183-design/visual-health-platform/blob/main/notebooks/colab_baseline_retfound.ipynb),
sur GPU T4, avec `HF_TOKEN` dans les Secrets Colab.

Options, formats de sortie et entraînement des têtes : [guide d'utilisation](docs/GUIDE.md).

[![Carte des zones suspectes servie avec K1, comparée aux masques d'experts, sur quatre images de test IDRiD tirées au hasard](docs/images/zones_suspectes_idrid.png)](docs/RESULTATS.md#localisation-des-lésions)

*Quatre images du lot de test IDRiD tirées au hasard : l'image, les masques d'experts (couleurs en
légende), puis la carte « zones suspectes » servie avec le dépistage K1, en cyan, telle que la démo
l'affiche. Elle est calculée par RETFound-Green, à part du score de K1 : une aide à la lecture,
approximative (cases, pas contours). Images : IDRiD, Porwal et al.,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Script](scripts/figure_zones_suspectes.py).*

**Tous les résultats, avec leurs intervalles de confiance et leurs plans :
[docs/RESULTATS.md](docs/RESULTATS.md).** <a id="idrid-doublons"></a>IDRiD est compté sur
473 images, après retrait de 43 images communes avec l'entraînement
([détail](docs/RESULTATS.md#idrid-doublons)).

## Limites

- Projet de recherche, sans validation clinique : les décisions ne sont pas un diagnostic.
- Les seuils choisis sur une base se transfèrent mal à une autre, et le score n'est pas une
  probabilité sur un nouveau site sans recalage.
- Trop de fausses alertes pour un usage de dépistage en l'état.
- Peau : usage limité à la dermoscopie ; mélanome moins bien classé chez les 40 ans ou moins et
  sur peau plus foncée ([sous-groupes](docs/plans/sous_groupes_phototypes.md)).
- La carte des lésions de `--explain` est approximative (cases, pas contours) : une carte sans
  couleur ne veut pas dire œil sain.

Détail des limites : [carte du modèle](docs/MODEL_CARD.md) et [résultats](docs/RESULTATS.md).

## Parcours d'une image

```mermaid
flowchart LR
    A[Image] --> B[Contrôle qualité]
    B --> C[Contrôle du type d'image]
    C --> D[K1, RETFound, RETFound-Green ou PanDerm]
    D --> E[Tête linéaire,<br/>ou réseau K1 complet]
    E --> F[Seuils par maladie]
    F --> G[Résultat de recherche<br/>avec avertissements]
```

## Structure

```
run_baseline.py         entraînement d'une tête : contrôle qualité -> RETFound -> tête -> AUROC
predict.py              prédiction sur une image nouvelle (K1, RETFound, RETFound-Green et PanDerm)
src/pipeline/           contrôle qualité, identification de modalité, inférence
src/data/               RFMiD, ODIR, APTOS, EyePACS, IDRiD, prétraitement crop-mask
src/models/             RETFound, RETFound-Green, K1 (ConvNeXt), fine-tuning, tête, cache d'embeddings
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
| [ROADMAP.md](docs/ROADMAP.md) | Feuille de route et étapes du projet |
| [USE_CASES.md](docs/USE_CASES.md) | Arbitrage entre fond d'œil, dermatologie et TSA |
| [CONFIANCE.md](docs/CONFIANCE.md) | Score de confiance : cas manqués et fausses alertes pour 1 000 images (yeux), par maladie et par sensibilité visée |
| [MODALITE.md](docs/MODALITE.md) | Routeur de modalité : fond d'œil, dermoscopie ou inconnu ; 998/1 000 images bien routées sur d'autres sources, un critère non atteint |
| [DERMATOLOGIE.md](docs/DERMATOLOGIE.md) | Seconde indication : plan fixé avant le run et résultats ISIC 2019 ; gain d'AUROC macro de PanDerm sur DINOv2-L de +0,037 [+0,030 ; +0,043] |
| [DROITS_DONNEES.md](docs/DROITS_DONNEES.md) | Droits des modèles et des données : sources, accords, points restants |
| [PARTNERS.md](docs/PARTNERS.md) | Fiche en anglais pour les partenaires de recherche : méthode, résultats, limites, ce qu'une collaboration demande |
| [VALEUR_COMMERCIALE.md](docs/VALEUR_COMMERCIALE.md) | Valeur commerciale du dépistage : résultats face à l'existant, ce qu'on peut proposer, ce qui manque |
| [PILOTE_K1.md](docs/PILOTE_K1.md) | Évaluation rétrospective de K1, critères à fixer et budget de travail |
| [PILOTE_PARTENAIRE.md](docs/PILOTE_PARTENAIRE.md) | Proposition de pilote, cibles partenaires, budget indicatif et critères de décision |
| [ADAPTATION_SITE.md](docs/ADAPTATION_SITE.md) | Adapter l'outil à un nouveau site : seuils à vérifier, données à fournir, temps de calcul mesurés |
| [CONTEXTE.md](docs/CONTEXTE.md) | Besoin, produits existants, cadre réglementaire et positionnement (sources datées) |
| [GLOSSAIRE.md](docs/GLOSSAIRE.md) | Termes médicaux et techniques expliqués aux non-spécialistes |
| [CHANGELOG.md](CHANGELOG.md) | Historique des versions |

## Licences et attributions

Code © 2026 Marc Su, tous droits réservés ([LICENSE](LICENSE)) ; les deux fichiers adaptés de
RETFound (`src/models/retfound_backbone.py`, `src/models/pos_embed.py`) restent attribués à
RETFound. Modèles et données de tiers, citations dues : [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md),
[DROITS_DONNEES.md](docs/DROITS_DONNEES.md). Les poids de base sont à obtenir séparément.
Pour citer ce travail : [CITATION.cff](CITATION.cff).

## Contact

Évaluation sur un centre, poids de K1, partenariat : Marc Su, [sumarc183@gmail.com](mailto:sumarc183@gmail.com).
Collaboration de recherche : [Marc.Su@etu.univ-paris1.fr](mailto:Marc.Su@etu.univ-paris1.fr).
Faille de sécurité ou donnée publiée par erreur : voir [SECURITY.md](SECURITY.md).
