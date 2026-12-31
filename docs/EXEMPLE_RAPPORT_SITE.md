# Exemple de rapport agrégé remis à un centre

**Exemple construit sur une base publique (Paraguay), pas sur les données d'un centre.**
31 décembre 2026. Les chiffres viennent de [`results/k1_paraguay_apparie.json`](../results/k1_paraguay_apparie.json)
et de [`results/k1_calibration.json`](../results/k1_calibration.json). Analyse exploratoire, par
image, sur une base déjà lue par le projet. Un vrai rapport suivrait un protocole fixé avec le
centre avant toute lecture ([pilote](PILOTE_K1.md)).

## 1. Question du centre

« Au seuil recommandé, combien de cas le modèle manquerait-il sur nos clichés, et combien
d'examens sains enverrait-il en relecture ? » En comparaison, à la demande du centre : « Et avec
un seuil réglé chez nous ? »

## 2. Données

| Élément | Valeur |
|---|---|
| Clichés | 1 437 après retrait des doublons exacts |
| Réglage du seuil local | 718 clichés |
| Mesure | 719 autres clichés, dont 363 avec une rétinopathie (toute forme) |
| Unité | image (pas d'identifiant patient dans cette base) |
| Modèle | K1, réseau classique, empreinte `3ba3997dfb046538` |

## 3. Résultats sur les mêmes 719 clichés

| Seuil | Sensibilité | Spécificité | Fausses alertes pour 100 | Cas manqués pour 100 |
|---|---:|---:|---:|---:|
| **Recommandé** (0,0452, fixé sur EyePACS) | 98,3 % | 55,1 % | 22,3 | 0,8 |
| Propre au centre (0,3896, réglé sur 718 clichés) | 89,8 % | 93,5 % | 3,2 | 5,1 |
| **Écart** [IC à 95 %] | −8,5 points [−11,6 ; −5,9] | +38,5 points [+33,5 ; +43,6] | **−19,1** [−22,0 ; −16,3] | **+4,3** [+2,9 ; +5,8] |

En nombres : 160 fausses alertes deviennent 23, et 6 cas manqués deviennent 37.

## 4. Lecture du score

Sur cette base, le score brut est déjà proche d'une probabilité (erreur de calibration 0,022) ; un
recalage sur le site ne l'améliore pas. Le score reste présenté comme un score.

## 5. Décision à prendre par le centre

**Au seuil recommandé**, le modèle repère 98,3 % des cas : 6 cas manqués sur 363, au prix de
22,3 fausses alertes pour 100 clichés. Le centre dit, avant l'analyse, si cette charge de
relecture lui convient. Le seuil propre au centre, mesuré en comparaison, réduit fortement la
relecture mais manque environ 4 cas de plus pour 100 clichés : avec une limite de 95 % de
sensibilité, par exemple, il ne conviendrait pas. Il n'est pas recommandé.

## 6. Limites

- Base déjà lue par le projet, par image, sans identifiant patient : pas une validation.
- Un seul découpage réglage / mesure ; la stabilité du seuil avec moins de clichés est à vérifier.
- Aucun score individuel transmis, aucun usage pour orienter un patient.
