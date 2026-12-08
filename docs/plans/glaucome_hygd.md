# Plan : la tête glaucome sur un second site (HYGD)

**Statut : proposé et validé par Marc le 8 décembre 2026, avant tout calcul.** Ce plan n'a pas
été soumis au tuteur avant le calcul. Il complète le [plan glaucome](glaucome.md) et
l'[adaptation du seuil sur PAPILA](adaptation_papila.md).

## Pourquoi

PAPILA n'a que 87 glaucomes : trop peu pour conclure nettement sur le recalage du seuil. On
ajoute un second site plutôt que de mélanger d'autres images à PAPILA : un seuil se choisit
pour un site, et mélanger deux appareils cacherait l'effet qu'on veut mesurer.

## Données

**HYGD** (Hillel Yaffe Medical Center, Hadera, Israël, 2022-2024 ; PhysioNet 1.1.0,
doi:10.13026/m92s-0z95, licence ODC-By 1.0, accès libre) : 747 fonds d'œil de 288 patients,
548 images de glaucome (186 patients) et 199 sans (102 patients) ; un appareil (Topcon DRI OCT
Triton, 45°). Diagnostic sur examen complet (pression, OCT, champ visuel, au moins un an de
suivi), pas sur la seule photo. Empreintes SHA-256 des 747 images vérifiées le 8 décembre.

**Indépendance** : le pré-entraînement de RETFound (MEH-MIDAS, Kaggle EyePACS) et AIROGS
(EyePACS) ne viennent pas de ce centre. Quasi-doublons avec AIROGS (cosinus ≥ 0,999) cherchés
sur les embeddings, avant tout score ; les images liées sont retirées.

## Ce qui est déjà connu (déclaré)

Seules les étiquettes ont été comptées. Aucun embedding ni aucun score n'a été calculé sur HYGD.
Le résultat de PAPILA sera peut-être connu avant ce calcul ; la méthode ci-dessous est fixée
avant de le lire.

## Méthode (fixée avant calcul)

- Tête locale du 27 novembre (RETFound `crop-mask`), inchangée ; toutes les images gardées,
  quel que soit leur score de qualité.
- **Partie 1, seuil gelé** (0,0626, choisi sur AIROGS) : AUROC, sensibilité et spécificité par
  image, IC à 95 % par bootstrap sur les patients (1 000 tirages, graine 42).
- **Partie 2, seuil adapté** : exactement la méthode de PAPILA (même code) : deux moitiés de
  patients croisées, stratifiées, graine 42 ; plus grand seuil donnant une sensibilité d'au
  moins 0,90 sur une moitié, appliqué à l'autre ; puis 25, 50 et 100 patients (500 tirages).

## Critères

- **Partie 1** : borne basse de l'AUROC ≥ 0,80 (critère du plan glaucome).
- **Partie 2** : borne basse de la sensibilité au seuil adapté ≥ 0,80 (critère de PAPILA et de
  FDR26).
- Sensibilité au seuil gelé et spécificités : rapportées, sans critère.

## Conséquences prévues

- Les deux résultats sont écrits tels quels dans la note J90, la note sur la 3e indication et
  `docs/ADAPTATION_SITE.md`, atteints ou non, à côté de ceux de PAPILA. Les deux sites ne sont
  pas fusionnés en un seul chiffre.
- Le seuil servi par `predict.py --glaucoma` **ne change pas**, et aucun autre réglage n'est
  essayé après lecture.

## Biais et limites déclarés

- Prévalence très enrichie (73 % d'images de glaucome) : la spécificité repose sur 102 patients
  et ne dit rien d'un dépistage réel.
- Un seul centre et un seul appareil ; pas de latéralité, donc mesure par image ; un patient
  compte de 1 à 14 images.
- L'IC ne tient pas compte de l'incertitude sur le choix du seuil ; la partie 25, 50 et 100
  patients la montre.
- Passage unique : le rapport `results/glaucome_hygd.json` n'est jamais réécrit.

## Résultat (passage unique du 8 décembre 2026)

`scripts/glaucome_hygd.py`, rapport `results/glaucome_hygd.json`. Aucun quasi-doublon avec
AIROGS ; 747 images gardées.

**Partie 1, critère non atteint** : AUROC **0,764 [0,711 ; 0,813]**, borne basse 0,711 < 0,80.
La tête sépare moins bien les images que sur ODIR (0,849) et PAPILA (0,828).

| 747 images, 548 glaucomes | Seuils adaptés (0,025 et 0,016) | Seuil gelé (0,0626) |
|---|---|---|
| **Sensibilité** | **0,898 [0,868 ; 0,928]** | 0,739 [0,686 ; 0,791] |
| Spécificité | 0,362 [0,279 ; 0,452] | 0,663 [0,588 ; 0,744] |

**Partie 2, critère atteint** : borne basse 0,868 ≥ 0,80. Mais recaler le seuil n'améliore pas
le classement des images : la sensibilité gagnée se paie en fausses alertes, près de deux
images sans glaucome sur trois.

| Patients annotés | Sensibilité médiane [5 % ; 95 %] | Spécificité médiane | Tirages ≥ 0,80 |
|---|---|---|---|
| 25 | 0,893 [0,764 ; 0,959] | 0,36 | 90 % |
| 50 | 0,895 [0,808 ; 0,949] | 0,36 | 96 % |
| 100 | 0,901 [0,845 ; 0,945] | 0,35 | 99,8 % |

**Lecture** : le recalage du seuil fonctionne sur les deux sites ; la tête elle-même se
généralise moins bien que ne le laissait penser ODIR. La cause n'a pas été étudiée. Comme
prévu, aucun autre réglage n'est essayé sur HYGD.

**Palier ajouté après lecture (8 décembre)** : pour la suite du glaucome, on a décidé d'un
premier palier à 0,75 (borne basse de l'AUROC), l'objectif restant 0,80. Ce palier est fixé
après avoir vu les résultats : il ne remplace pas le critère de ce plan. À titre indicatif,
ODIR (0,818) et PAPILA (0,770) le passent, pas HYGD (0,711).
