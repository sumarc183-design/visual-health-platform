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
