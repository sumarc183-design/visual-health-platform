# Plan : dépistage de la rétinopathie par patient (deux yeux)

**Statut : proposé et validé par le tuteur le 25 novembre 2026 (Point du 25-11), avant tout calcul.**
Aucun score n'a été agrégé par patient au moment de l'écriture. Seules la structure des
données (patients, yeux, images par œil) et la répartition des étiquettes ont été lues.
Le commit qui ajoute ce fichier sert d'empreinte : le calcul ne sera lancé qu'après sa
validation, et le script citera ce commit.

## Pourquoi

Le réglage `--dr-screening` (tête Green « RFMiD + EyePACS », seuil 0,1238 choisi sur la
validation EyePACS pour une sensibilité de 0,90 par image) décide **image par image**. Sur
DeepDRiD, il atteint une sensibilité de 0,946 [0,928 ; 0,961], mais une spécificité de
0,47 [0,43 ; 0,52] seulement : environ une personne sans rétinopathie sur deux serait
adressée.

En pratique, le dépistage décide **par patient** : on adresse une personne si au moins un
œil le justifie. Deux effets sont attendus, en sens contraires :

- agréger par le maximum des yeux augmente la sensibilité, mais baisse la spécificité au
  même seuil ;
- un seuil choisi directement au niveau du patient, pour la même sensibilité visée de 0,90,
  peut alors être plus élevé, et la spécificité remonter. Faire la moyenne des deux photos
  d'un même œil (DeepDRiD) réduit aussi le bruit d'une image isolée.

La question est de savoir si le bilan net relève la spécificité sans perdre la sensibilité.

## Données (scores déjà archivés, aucun nouvel embedding)

| Rôle | Base | Unité | Contenu | Source des scores |
|---|---|---|---|---|
| Choix du seuil | EyePACS, validation (20 %, coupée par patient, comme le 12 nov.) | Patient | 1 image par œil, 2 yeux | Embeddings Green 392 px locaux + tête servie |
| Mesure principale | DeepDRiD (train, val, eval : 2 000 images) | Patient | 500 patients, 1 000 yeux, 2 images par œil | `results/confirmation_deepdrid.npz` (`p_dr_screening`) |
| Confirmation | Messidor-2 (1 744 images) | Patient | 874 patients, 1 image par œil (4 patients avec un seul œil) | `results/confirmation_messidor2.npz` |

DDR est exclu : il n'a pas d'identifiant patient (seulement des groupes horaires).

**Étiquettes** : un œil est positif si son grade est ≥ 1 (toute rétinopathie, comme le
réglage actuel). Pour les 2 yeux de DeepDRiD dont les deux images ont des grades
différents, on prend le maximum. Un patient est positif si au moins un œil l'est.

## Règles comparées

| Règle | Score de l'œil | Score du patient | Seuil |
|---|---|---|---|
| A, référence | Maximum des images | Maximum des yeux | Seuil actuel 0,1238 (par image) |
| B, principale | Moyenne des images | Maximum des yeux | Choisi sur la validation EyePACS au niveau patient, sensibilité 0,90 |
| C, secondaire | Maximum des images | Maximum des yeux | Comme B |

Sur EyePACS et Messidor-2 (1 image par œil), B et C sont identiques. Ils ne diffèrent que
sur DeepDRiD. Le seuil de B est choisi une seule fois, sur EyePACS, et n'est jamais réglé sur
DeepDRiD ni sur Messidor-2. La règle de choix est celle du 12 novembre
(`src/eval/decision.choose_threshold`, politique « sensitivity », cible 0,90), appliquée
aux scores des patients.

## Critères (fixés)

Mesure principale sur DeepDRiD, par patient, avec des IC à 95 % par bootstrap apparié sur
les patients (1 000 tirages, graine 42) :

1. **Spécificité** : écart B − A, borne basse de l'IC > 0 ;
2. **Sensibilité de B** : borne basse de l'IC ≥ 0,80, le même critère que la décision du
   12 novembre.

Les deux critères doivent être atteints. Messidor-2 sert de confirmation : on rapporte les
mêmes mesures, sans critère, et on signale tout écart de sens.

Rapportés aussi, sans critère : la VPP et la VPN par patient, le nombre de patients
adressés pour 100, la sensibilité « à adresser » (grade ≥ 2), la règle C, et la règle A au
niveau image pour rappel.

## Conséquence prévue

- **Critères atteints** : on propose au tuteur une décision par patient dans `predict.py`.
  Une option prendrait les images d'un même patient et donnerait une décision unique avec
  le seuil B. Le réglage par image resterait disponible.
- **Critères non atteints** : on garde le réglage par image et on documente le résultat.
  La spécificité devra alors venir d'ailleurs, par exemple d'un recalibrage sur des images
  du site.

## Réserves

- DeepDRiD et Messidor-2 ont déjà servi à la confirmation de Green. Les scores par image
  ont été vus, mais jamais agrégés par patient, et aucun seuil n'y a été réglé.
- 1 062 images DeepDRiD sur 2 000 sont notées de qualité insuffisante. On les garde toutes,
  comme dans la confirmation, et on rapporte aussi le résultat restreint aux images de bonne
  qualité, sans critère.
- La licence d'EyePACS est limitée à sa compétition. Il est gardé en complément par décision
  du tuteur, et ses scores par image restent en local.
- Le seuil reste celui d'un programme de dépistage (sensibilité visée 0,90) ; le compromis
  lui-même n'est pas rediscuté ici.

## Exécution prévue (après validation)

Un script `scripts/dr_screening_patient.py`, sur CPU, en quelques minutes, sans GPU. Il écrira
`results/dr_screening_patient.json` (totaux seulement, aucune donnée par image) et sera
couvert par un test des règles d'agrégation sur des données synthétiques.
