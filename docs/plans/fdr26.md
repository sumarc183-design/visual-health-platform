# Plan : validation externe du dépistage sur FDR26 (Maroc)

**Statut : proposé et validé par le tuteur le 7 décembre 2026, avant tout calcul
d'embedding sur FDR26.** Seuls la structure des fichiers et le décompte des stades
ont été lus (comme pour DeepDRiD, `scripts/confirmation_deepdrid.py`).

## Pourquoi

Le dépistage (`predict.py --dr-screening`) est validé sur trois bases vues par aucun des
deux modèles : Messidor-2 (France), IDRiD (Inde), DeepDRiD (Chine). Aucune ne vient
d'Afrique. FDR26 apporte un quatrième centre, sur un autre continent, avant la note J90.

## Données

FDR26 (Zenodo, [10.5281/zenodo.23101200](https://doi.org/10.5281/zenodo.23101200), v3,
2 octobre 2026 ; licences CC BY 4.0 et MIT) : fonds d'œil du service d'ophtalmologie du
CHU Mohammed VI d'Oujda (Maroc), gradés par des ophtalmologistes selon la classification
ALFEDIAM en cinq stades (0 : pas de rétinopathie ; 1 : minime ; 2 : modérée ; 3 : sévère ;
4 : proliférante).

- 3 000 images, **1 918 patients** (identifiant patient = 8 premiers caractères de
  `image_id`, 1 à 8 images par patient ; 407 patients ont des stades différents entre images).
- Stades : 505 / 701 / 583 / 632 / 579. **Répartition enrichie** (17 % sans rétinopathie),
  pas la prévalence d'un dépistage réel.
- Tous diabétiques (type 2 : 2 794 images, type 1 : 206) ; sexe, âge.
- Pas d'œil (droite/gauche), pas de caméra, pas de qualité d'image, pas de découpage officiel.
- **Constaté à l'extraction, avant tout calcul (7 décembre)** : sommes MD5 conformes à
  Zenodo ; l'image `2T2SALA702` est absente de `Fundus_FDR26.zip` (retirée, nom publié) ;
  le fichier `2F993EP902(2).jpg`, sans grade, est une copie exacte de `2F993EP902.jpg`
  (même MD5) et n'est pas utilisé. Mesure sur **2 999 images**.
- Absente des deux pré-entraînements (Green : AIROGS, DDR, ODIR ; RETFound : MEH-MIDAS,
  EyePACS) et publiée après eux ; jamais utilisée dans le projet. Les masques de vaisseaux
  ne servent pas.

## Mesures (identiques à DeepDRiD)

1. **Principal — dépistage** (tête et seuil servis par `predict.py --dr-screening`,
   inchangés) : sensibilité « toute rétinopathie » (stade ≥ 1), IC à 95 % par bootstrap sur
   les patients (1 000 tirages, graine 42). **Critère : borne basse ≥ 0,80.**
   Rapportés : spécificité (505 images), sensibilité « à adresser » (stade ≥ 2) ; VPP
   donnée mais non interprétable (prévalence enrichie).
2. **Secondaire — Green contre RETFound** : tête « rétinopathie » apprise sur
   l'entraînement RFMiD pour chaque modèle (réglages de la baseline, graine 42) ; écart
   d'AUROC « toute rétinopathie », Green − RETFound, bootstrap apparié sur les patients.
   **Critère : borne basse > 0.**
3. Descriptifs, sans critère : sensibilité et spécificité par type de diabète, sexe et
   tranche d'âge ; AUROC « à adresser ».

## Contrôles avant mesure

- Images presque identiques (cosinus des embeddings Green ≥ 0,999) à une image ayant servi
  à apprendre les têtes (RFMiD, EyePACS) : retirées, leur nombre publié.
- Images illisibles ou refusées par le contrôle qualité : comptées et publiées, gardées
  dans la mesure (comme sur DeepDRiD).
- Passage unique : le rapport `results/confirmation_fdr26.json` n'est jamais réécrit.

## Conséquences prévues

- Critère principal atteint : README, guide et note J90 citent quatre bases indépendantes
  sur trois continents.
- Non atteint : limites ajoutées au README et à la note J90 ; seuil inchangé (pas de
  réglage sur FDR26).
- Secondaire : atteint → Green confirmé sur trois bases indépendantes sur quatre ; sinon
  → deux sur quatre, publié tel quel.

## Réserves déclarées

- Un seul centre ; caméra inconnue ; classification ALFEDIAM proche mais distincte de
  l'échelle internationale (ICDR) utilisée par les autres bases.
- Prévalence enrichie : spécificité et VPP ne se transposent pas à un dépistage réel.
- Pas de latéralité : pas de décision par patient à deux yeux (`--patient-eyes`).
- Calcul : embeddings Green et RETFound des 3 000 images sur le processeur du PC (durée à
  chronométrer avant le lancement, déclarée ici si elle change le calendrier).

## Résultat (passage unique du 7 décembre 2026)

`scripts/confirmation_fdr26.py`, rapport `results/confirmation_fdr26.json`. 2 999 images,
1 918 patients ; aucune image presque identique à une image d'apprentissage des têtes ;
`2T2SALA702` absente de l'archive. IC à 95 % par bootstrap sur les patients.

| Mesure | Résultat | Critère |
|---|---|---|
| **Dépistage : sensibilité « toute rétinopathie »** (seuil servi, inchangé) | **0,621 [0,598 ; 0,644]** | borne basse ≥ 0,80 : **non atteint** |
| Spécificité (504 images sans rétinopathie) | 0,821 [0,785 ; 0,854] | rapportée |
| Sensibilité « à adresser » (stade ≥ 2) | 0,755 | rapportée |
| VPP | 0,945 | non interprétable (prévalence enrichie) |
| AUROC « toute rétinopathie », Green / RETFound (tête RFMiD) | 0,778 / 0,705 | — |
| **Green − RETFound** | **+0,073 [+0,046 ; +0,101]** | borne basse > 0 : **atteint** |
| AUROC « à adresser », Green / RETFound | 0,848 / 0,797 | — |

**Lecture.** Le seuil choisi sur EyePACS ne se transpose pas à FDR26 : la sensibilité chute
(0,62 contre 0,83 à 0,96 sur les trois autres bases) et la spécificité monte (0,82 contre
0,41 à 0,48). Les scores sont décalés vers le bas sur cette base, ce qui est le défaut connu
des seuils transportés d'un site à l'autre. Green reste meilleur que RETFound : il est confirmé
sur **trois bases indépendantes sur quatre** (Messidor-2, DeepDRiD, FDR26 ; pas d'écart sur
IDRiD).

Descriptifs (sans critère) : sensibilité par type de diabète 0,60 (type 1, 206 images) et
0,62 (type 2) ; par sexe 0,62 et 0,62 ; par âge 0,57 (< 50 ans), 0,59 (50-64) et 0,67
(≥ 65). Aucun sous-groupe n'explique la baisse à lui seul.

**Conséquences, comme prévu.** Seuil inchangé (aucun réglage sur FDR26). Limite ajoutée au
README, à la fiche partenaires et à la note J90 : sur un nouveau site, le seuil du dépistage
doit être vérifié et, si besoin, fixé de nouveau sur les images du site, selon un plan écrit
(`docs/ADAPTATION_SITE.md`).

Réserve sur la mesure secondaire : le cache RETFound de RFMiD n'a pas pu vérifier
l'empreinte du checkpoint sur ce poste (avertissement du script : « valeur inconnue
sur cette machine ») ; les embeddings FDR26, eux, sont calculés et vérifiés sur ce poste.
