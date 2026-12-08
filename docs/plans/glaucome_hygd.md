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
