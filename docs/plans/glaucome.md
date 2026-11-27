# Plan : glaucome sur fond d'œil, tête ajoutée au socle rétine (piste J90)

**Statut : proposé le 26 novembre 2026, validé tel quel par le tuteur le 27 novembre 2026,
avant tout calcul.** Aucun embedding ni aucun score de glaucome n'a été calculé à la
validation. Les prérequis ci-dessous sont vérifiés et notés avant le premier calcul.

## Pourquoi

C'est la seule piste de 3e indication qui ne dépend d'aucune collaboration (voir
[`TROISIEME_INDICATION.md`](../TROISIEME_INDICATION.md)). Elle montre l'ajout d'une tête au
socle rétine en suivant `docs/MODULARITE.md`, sans toucher au modèle figé. Le sujet est
très étudié : l'intérêt est la démonstration du socle, pas la nouveauté.

## Données

| Rôle | Base | Contenu | Remarque |
|---|---|---|---|
| Apprentissage et validation | AIROGS lite (sur le poste) | 15 000 fonds d'œil, « glaucome à adresser » oui ou non | images issues d'EyePACS |
| Confirmation externe principale | ODIR-5K, classe G, étiquettes **par œil** | Chine, autre appareil | déjà sur le poste ; étiquettes par œil reconstruites |
| Confirmation externe secondaire | PAPILA | Espagne, glaucome confirmé cliniquement | à télécharger, licence à vérifier |

## Prérequis, vérifiés avant tout calcul

Ce sont les leçons de DDR pour Green et d'ISIC 2024 pour PanDerm.

- **Modèle figé : RETFound.** Green est écarté pour ce plan, parce qu'il a vu une partie
  d'AIROGS et tout ODIR en pré-entraînement.
- **Recouvrement avec le pré-entraînement de RETFound** : ce pré-entraînement contient Kaggle
  EyePACS, et AIROGS vient aussi d'EyePACS. Ce recouvrement ne gêne pas l'apprentissage, mais
  il interdit de se servir d'AIROGS comme preuve. On vérifie aussi qu'ODIR et PAPILA n'en
  font pas partie, d'après l'article. Sinon, la base concernée ne compte pas comme
  confirmation.
- **Licences** : AIROGS et PAPILA, notées dans `docs/DROITS_DONNEES.md` avant tout
  téléchargement ou calcul.
- **Doublons** : contrôle de quasi-doublons entre AIROGS et chaque base de confirmation, comme
  pour la peau.

### État des prérequis (27 novembre 2026, avant tout calcul)

| Prérequis | État | Source |
|---|---|---|
| Pré-entraînement de RETFound | MEH-MIDAS et Kaggle EyePACS seulement : ni ODIR ni PAPILA. PAPILA n'apparaît que parmi les tests de l'article de RETFound, pas dans son pré-entraînement | article de RETFound ; `third_party/retfound/BENCHMARK.md` |
| Provenance d'AIROGS Lite | fichiers locaux identiques à ceux du dépôt Zenodo (md5 de `cfp.zip` et de `dev_labels.csv` vérifiés) | doi:10.5281/zenodo.7056954 |
| Licence AIROGS Lite | CC BY-NC-ND 4.0, notée dans `docs/DROITS_DONNEES.md`. La clause ND laisse ouvert le statut d'une tête apprise : d'ici là, la tête reste hors du dépôt | page Zenodo |
| Licence PAPILA | CC BY 4.0, lue sur la page figshare le 27 nov. ; citer l'article (doi:10.1038/s41597-022-01388-1). Archive v1.1, 488 images, md5 notée | `docs/DROITS_DONNEES.md` |
| Quasi-doublons | à faire sur les embeddings, avant toute lecture des scores | — |

Effectifs, comptés sur les étiquettes seulement (aucun score) : AIROGS Lite, 1 500 RG sur
15 000 ; ODIR (`full_df.csv`, 6 392 images, base des embeddings), 272 yeux « glaucoma »
et 41 « suspected glaucoma » seul (le tableur d'origine, 7 000 yeux, en donne 282 et 44) ; PAPILA, d'après l'article, 87 yeux glaucome, 68 suspects et 333 sains.

### Précisions validées par le tuteur le 27 novembre 2026, avant le calcul

1. **Yeux suspects** (41 dans ODIR, 68 dans PAPILA), non prévus par le plan : ils sont
   exclus de l'analyse principale (glaucome contre aucune mention de glaucome), puis
   rapportés à part, sans critère.
2. **Tête apprise sur une base ND** : la conséquence prévue « enregistrée dans `heads/` »
   devient « gardée en local, hors du dépôt »
   (`results/glaucoma_head.pt`, non versionné), tant que le statut de la tête au regard de la
   licence n'est pas tranché.

## Méthode (fixée)

- Tête linéaire (`fit_head`, graine 42) sur les embeddings RETFound `crop-mask`.
- AIROGS est découpé en 80 % pour l'apprentissage et 20 % pour la validation. AIROGS lite n'a
  pas d'identifiant patient : le découpage se fait par image, et c'est une réserve.
- Seuil « sensibilité » (cible 0,90), choisi sur la validation AIROGS et appliqué tel quel
  aux bases de confirmation.

## Critères (fixés)

- **Principal, sur ODIR (classe G, par œil)** : la borne basse de l'IC à 95 % de l'AUROC est
  au moins de 0,80. Le bootstrap est apparié par patient : 1 000 tirages, graine 42.
- **Secondaire, sur PAPILA** : même règle, rapportée sans conclure si la base a moins de
  30 glaucomes.
- Sensibilité et spécificité au seuil choisi, rapportées sans critère.

## Conséquence prévue

- **Critère principal atteint** : la tête est gardée en local avec son contrat (précision 2),
  sans option dans `predict.py` ni entrée dans le registre tant que la licence n'est pas
  tranchée. Elle alimente la note J90.
- **Critère non atteint** : le résultat est écrit tel quel dans la note J90. Rien n'est servi.
- Dans les deux cas, aucun réglage n'est fait après lecture des bases de confirmation.

## Réserves

- Le « glaucome à adresser » d'AIROGS, le « G » d'ODIR et le diagnostic de PAPILA ne sont
  pas la même définition. L'écart sera décrit, pas corrigé.
- ODIR a déjà été lu pour la baseline à 8 classes. La classe G n'a jamais servi de
  confirmation pour une tête apprise sur AIROGS.

## Exécution prévue (après validation)

Sur CPU :
- `scripts/extract_embeddings.py` pour AIROGS ;
- un script `scripts/glaucoma_head.py`, qui écrit `results/glaucoma_head.json` (totaux
  seulement) ;
- un test sur données synthétiques.

Passage unique.

## Résultat (passage unique du 27 novembre 2026)

Calculé une seule fois le 27 novembre à 12 h 36, après la validation du plan et des deux
précisions (`scripts/glaucoma_head.py`, `results/glaucoma_duplicates.json`,
`results/glaucoma_head.json`). La tête est gardée en local (`results/glaucoma_head.pt`, non
versionné).

**Doublons** (cosinus >= 0,999) : 2 paires dans AIROGS, regroupées avant le découpage
(14 998 groupes) ; aucune entre AIROGS et ODIR, aucune entre AIROGS et PAPILA. Aucune image
de confirmation n'a été retirée.

**Apprentissage** : 12 000 images AIROGS ; validation sur 3 000 (306 RG), AUROC 0,940
[0,926 ; 0,953]. Seuil « sensibilité 0,90 » choisi sur cette validation : 0,0626.

| Base (suspects exclus) | Yeux | Glaucomes | Patients | AUROC [IC 95 %] | Sensibilité au seuil | Spécificité au seuil |
|---|---|---|---|---|---|---|
| **ODIR** (principale) | 6 351 | 272 | 3 351 | **0,849 [0,818 ; 0,880]** | 0,857 [0,809 ; 0,901] | 0,639 [0,624 ; 0,655] |
| **PAPILA** (secondaire) | 420 | 87 | 210 | **0,828 [0,770 ; 0,886]** | 0,287 [0,185 ; 0,409] | 0,991 [0,981 ; 1,000] |

Suspects comptés comme glaucome (rapporté sans critère) : ODIR 0,844 [0,815 ; 0,872] sur
6 392 yeux ; PAPILA 0,780 [0,725 ; 0,835] sur 488 yeux.

- **Critère principal atteint** : borne basse 0,818 >= 0,80 sur ODIR.
- **Critère secondaire non atteint** : borne basse 0,770 < 0,80 sur PAPILA (87 glaucomes,
  donc la règle s'applique). L'estimation centrale (0,828) est proche de celle d'ODIR, mais
  l'intervalle est large.
- **Le seuil ne se transpose pas à PAPILA** : la sensibilité tombe à 0,29, avec une
  spécificité de 0,99. Les scores y sont plus bas que sur AIROGS et ODIR (autre appareil,
  images de 2 576 × 1 934 px, glaucome diagnostiqué cliniquement). Comme prévu, rien n'est
  réglé après lecture des bases de confirmation : c'est une limite, écrite telle quelle.

**Conséquence, appliquée comme prévue** : la tête reste en local avec son contrat, sans
option dans `predict.py` ni entrée au registre (précision 2). Elle alimente la note J90 :
l'ajout d'une tête au socle rétine fonctionne en ordonnancement (AUROC), mais le seuil
dépend de l'appareil, comme pour la rétinopathie hors site.
