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
