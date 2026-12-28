# Plan : décision par patient (règle B) avec le réseau classique K1

**Statut : écrit le 27 décembre 2026, avant tout calcul.** Aucun score de K1 n'a été agrégé par
patient. Le commit qui ajoute ce fichier et `scripts/k1_par_patient.py` sert d'empreinte ; le
calcul n'est lancé qu'après ce commit, une seule fois.

## Pourquoi

La réponse du 23 décembre propose de servir K1 pour le dépistage à la place de V
([réponse](../REPONSE_DEMANDES_23_DEC.md), décision 1). La décision par patient
(`predict.py --patient-eyes`, démo) applique la règle B, dont le seuil a été mesuré avec V
([plan](depistage_par_patient.md)) : il ne vaut pas pour K1. Sans cette mesure, la décision
par patient reste refusée avec K1, et seule la décision par image est servie.

## Méthode, identique au plan du 25 novembre

Même règle, mêmes bases, mêmes critères ; seuls les scores changent.

| Élément | Valeur |
|---|---|
| Règle B | Moyenne des images de chaque œil, maximum des deux yeux |
| Seuil B | Choisi au niveau patient sur la validation EyePACS de K1 (998 images, coupe de la tête servie), sensibilité 0,90, `choose_threshold` |
| Règle A, référence | Maximum des images, seuil par image servi de K1 (0,0452) |
| Mesure principale | DeepDRiD, 500 patients, 2 images par œil |
| Confirmation | Messidor-2, 874 patients, sans critère |
| Scores | Ceux de K1 déjà calculés (étape 1 de G, 23 déc.), empreinte de K1 vérifiée, mêmes clés que la confirmation de V |

**Critères sur DeepDRiD** (IC à 95 % par bootstrap apparié sur les patients, 1 000 tirages,
graine 42) :

1. spécificité B − A, borne basse > 0 ;
2. sensibilité de B, borne basse ≥ 0,80.

Rapportés sans critère, comme pour V : Messidor-2, DeepDRiD restreint aux images de bonne
qualité, VPP, VPN, adressés pour 100, sensibilité « à adresser » (grade ≥ 2), règle C.

## Conséquence prévue

- **Critères atteints** : le fichier `results/dr_screening_patient_k1.json` est lu par
  `load_patient_rule` ; la décision par patient est servie avec K1, comme avec V.
- **Critères non atteints** : la décision par patient reste refusée avec K1, avec un message
  qui le dit ; la décision par image reste servie. Le résultat est publié tel quel.

## Réserves

- DeepDRiD et Messidor-2 ont déjà servi (confirmation de V, étape 1 de G) : ce n'est pas une
  validation indépendante. Elle ne remplace pas la mesure par patient sur une base jamais lue,
  qui attend toujours une base avec identifiants patient (SaNMoD, FGADR).
- EyePACS : licence de la compétition, gardé en complément comme pour V ; scores en local.

## Exécution

`python scripts/k1_par_patient.py` sur le PC, CPU, quelques minutes ; passage unique
(`single_run`) ; totaux seulement.

## Résultat (28 décembre 2026, passage unique)

Calcul lancé une seule fois après le commit du plan (`69d26c6`) ; résultat dans
`results/dr_screening_patient_k1.json`. Seuil B choisi sur la validation EyePACS de K1 :
0,0642 (499 patients, sensibilité 0,900, spécificité 0,519). Seuil par image de la règle A :
0,0452.

**DeepDRiD (mesure principale)** : 500 patients, dont 337 avec une rétinopathie (grade ≥ 1).

| Règle | Sensibilité | Spécificité | Adressés pour 100 | Sensibilité « à adresser » (grade ≥ 2, 248 patients) |
|---|---|---|---|---|
| A, référence (seuil par image, max) | 0,994 [0,985 ; 1,000] | 0,135 [0,081 ; 0,188] | 95 | 1,000 |
| **B, principale (moyenne par œil, seuil B)** | **0,985 [0,971 ; 0,997]** | **0,319 [0,250 ; 0,392]** | 89 | 1,000 |
| C, secondaire (max, seuil B) | 0,994 | 0,209 | 93 | 1,000 |

**Critères : atteints tous les deux.**

1. Écart de spécificité B − A : +0,184 [+0,131 ; +0,248], borne basse > 0 ;
2. Sensibilité de B : 0,985, borne basse 0,971 ≥ 0,80.

**Messidor-2 (confirmation, sans critère)** : 874 patients, dont 423 malades. B et C sont
identiques, car il y a une seule image par œil.

| Règle | Sensibilité | Spécificité | Adressés pour 100 | Sensibilité « à adresser » (268 patients) |
|---|---|---|---|---|
| A | 0,953 [0,929 ; 0,972] | 0,330 [0,287 ; 0,375] | 81 | 1,000 |
| B | 0,931 [0,905 ; 0,955] | 0,412 [0,369 ; 0,458] | 75 | 0,996 |

Le gain de spécificité va dans le même sens (+0,082 [+0,056 ; +0,107]) et la borne basse de
la sensibilité reste au-dessus de 0,80.

**DeepDRiD, images de bonne qualité seulement (sans critère)** : 327 patients. Pour B,
sensibilité 0,976 et spécificité 0,455.

**Lecture**

- La règle B réduit les fausses alertes de K1 par patient sans perte notable de sensibilité :
  111 faux positifs au lieu de 141 sur DeepDRiD, 265 au lieu de 302 sur Messidor-2.
- Face à la règle B avec V ([plan](depistage_par_patient.md)), K1 ne se place pas au même
  point de fonctionnement. Sur DeepDRiD, il garde plus de sensibilité (0,985 contre 0,917)
  mais moins de spécificité (0,319 contre 0,577). Sur Messidor-2, il garde plus de
  sensibilité (0,931 contre 0,813) pour une spécificité proche (0,412 contre 0,443,
  intervalles chevauchants).
- Le seuil B fixé sur EyePACS à 0,90 de sensibilité donne 0,985 sur DeepDRiD : il se
  transporte mal d'une base à l'autre, d'où le recalage par site prévu avant tout usage.

**Conséquence** : critères atteints. `load_patient_rule` lit ce fichier pour la tête de K1 ;
la décision par patient sera servie avec K1 dès que K1 sera servi pour le dépistage.
