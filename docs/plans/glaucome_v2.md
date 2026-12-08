# Plan : une tête glaucome apprise sur plusieurs sites (v2)

**Statut : proposé et validé par Marc le 8 décembre 2026, avant tout calcul.** Ce plan n'a pas
été soumis au tuteur avant le calcul. Suite des résultats sur [HYGD](glaucome_hygd.md) et
[PAPILA](adaptation_papila.md).

## Pourquoi

La tête du 27 novembre (v1), apprise sur AIROGS seule, classe moins bien hors de ses sources :
AUROC 0,849 sur ODIR, 0,828 sur PAPILA, 0,764 sur HYGD. Question : une tête apprise sur
plusieurs sites, avec un modèle figé mieux adapté si besoin, fait-elle mieux sur un site
qu'aucune étape n'a vu ?

## Données

| Rôle | Base | Contenu |
|---|---|---|
| Développement | AIROGS Lite (EyePACS) | 15 000 images, 1 500 glaucomes à adresser |
| Développement | ODIR (Chine) | 6 351 yeux, 272 glaucomes (suspects exclus) |
| Développement | PAPILA (Espagne) | 420 yeux, 87 glaucomes (suspects exclus) |
| Développement | HYGD (Israël) | 747 images, 548 glaucomes |
| **Test final** | **Chákṣu IMAGE (Inde)** | 1 345 images, 188 « glaucome suspecté » ; trois appareils (Remidio 1 074, Bosch 145, Forus 126) |

ODIR, PAPILA et HYGD ont déjà été lues : elles passent en développement et ne pourront plus
servir de preuve pour la v2.

**Chákṣu** : CC BY 4.0 (métadonnées du DOI 10.6084/m9.figshare.20123135, lues le 8 décembre).
Étiquette : avis d'au moins trois ophtalmologues sur cinq, d'après la photo. Le découpage
Train/Test des auteurs n'est pas utilisé. Absente des sources de pré-entraînement de RETFound
(MEH-MIDAS, Kaggle EyePACS) et de RETFound-Green (AIROGS en partie, DDR, ODIR). Seules les
étiquettes ont été comptées : aucun embedding, aucun score.

## Méthode (fixée avant calcul)

**Étape 1, choix de la variante, sur le développement seulement.** Six variantes :

- deux modèles figés : RETFound (224 px) et RETFound-Green (392 px) ;
- trois apprentissages : AIROGS seule ; les bases réunies telles quelles ; les bases équilibrées
  (3 000 images par site et par classe, tirées avec remise si besoin), pour que l'appareil d'un
  site ne suffise pas à prédire le glaucome (73 % de glaucomes dans HYGD, 10 % dans AIROGS).

Chaque variante est jugée en laissant un site de côté : la tête qui note PAPILA n'a pas vu
PAPILA, de même pour HYGD. **Règle de choix : meilleure moyenne des deux AUROC.** ODIR laissée
de côté est rapportée sans compter, car Green l'a vue en pré-entraînement. Tête linéaire du
projet (`fit_head`, graine 42), sans autre réglage. La variante retenue est réapprise sur les
quatre bases. Seuil : sensibilité 0,90 sur les scores de PAPILA et HYGD laissées de côté.

**Le choix, le seuil et l'empreinte de la tête sont commités avant l'étape 2.**

**Étape 2, test unique sur Chákṣu.** Tête v2 contre tête v1, mêmes images. Quasi-doublons avec
le développement (cosinus ≥ 0,999) retirés avant tout score ; quasi-doublons internes regroupés.
IC à 95 % par bootstrap (1 000 tirages, graine 42), différence appariée.

## Critères

- **Palier** : borne basse de l'AUROC de la v2 sur Chákṣu ≥ 0,75.
- **Objectif** : borne basse ≥ 0,80.
- **Remplacement de la v1** : palier atteint **et** borne basse du gain (v2 − v1) > 0.
- Sensibilité et spécificité au seuil fixé, AUROC par appareil (à partir de 30 glaucomes) :
  rapportées, sans critère.

## Conséquences prévues

- **Remplacement acquis** : la v2 peut devenir la tête de `predict.py --glaucoma`, dans un
  changement séparé ; elle reste locale (clause ND d'AIROGS, licence d'ODIR inconnue).
- **Sinon** : la v1 reste en place et le résultat est écrit tel quel.
- Aucun réglage après lecture de Chákṣu. Un nouvel essai demanderait une autre base de test.

## Biais et limites déclarés

- Le palier de 0,75 a été choisi après les résultats de la v1 sur HYGD, mais avant tout calcul de
  ce plan et sans rien connaître des scores sur Chákṣu.
- L'étiquette de Chákṣu vient de la photo seule, pas d'un examen complet comme dans HYGD ; elle
  ressemble plus au « glaucome à adresser » d'AIROGS. Un bon résultat ne vaudrait pas preuve
  contre un diagnostic clinique.
- Pas d'identifiant de patient dans Chákṣu (sauf une partie des images Bosch) : deux yeux d'un
  même patient peuvent compter comme indépendants, et l'IC est sans doute un peu trop étroit.
- Choisir parmi six variantes rend les AUROC de l'étape 1 optimistes : seul Chákṣu compte.
- Un seul pays et surtout un appareil (Remidio, 80 % des images).
- Passages uniques : `results/glaucome_v2_selection.json` et `results/glaucome_v2_chaksu.json` ne
  sont jamais réécrits.

## Étape 1 : variante retenue (8 décembre 2026, avant toute lecture de Chákṣu)

AUROC de chaque site laissé de côté ([résultat](../../results/glaucome_v2_selection.json)) :

| Variante | PAPILA | HYGD | **Moyenne (règle de choix)** | ODIR (pour information) |
|---|---|---|---|---|
| RETFound, AIROGS seule | 0,844 | 0,773 | 0,809 | 0,853 |
| **RETFound, bases réunies** | 0,878 | 0,793 | **0,836** | 0,858 |
| RETFound, bases équilibrées | 0,824 | 0,846 | 0,835 | 0,783 |
| Green, AIROGS seule | 0,829 | 0,602 | 0,715 | 0,882 |
| Green, bases réunies | 0,840 | 0,663 | 0,752 | 0,880 |
| Green, bases équilibrées | 0,807 | 0,714 | 0,760 | 0,854 |

**Retenue : RETFound, bases réunies**, de très peu devant les bases équilibrées (0,001 d'écart,
non interprétable) ; la règle fixée est appliquée telle quelle. Seuil 0,0445. Empreinte de la
tête : `e2e018c434a895e44cb6d70a7a272b6f28aa166b9501733e24b706ec89266e3c`. Ces AUROC ont servi à
choisir : elles ne sont pas une preuve.

## Étape 2 : résultat sur Chákṣu (passage unique du 8 décembre 2026)

1 345 images, 188 « glaucome suspecté » ; aucun quasi-doublon avec le développement, 8 paires
internes regroupées ([résultat](../../results/glaucome_v2_chaksu.json)).

| | v2 (bases réunies) | v1 (AIROGS seule) |
|---|---|---|
| **AUROC** | **0,650 [0,612 ; 0,695]** | 0,650 [0,604 ; 0,694] |
| Sensibilité au seuil fixé | 0,330 [0,258 ; 0,394] | 0,245 [0,186 ; 0,313] |
| Spécificité au seuil fixé | 0,809 [0,786 ; 0,832] | 0,888 [0,868 ; 0,906] |
| AUROC, appareil Remidio (1 074 images) | 0,679 [0,634 ; 0,721] | 0,668 [0,622 ; 0,714] |

- **Palier 0,75 : non atteint** (borne basse 0,612). **Objectif 0,80 : non atteint.**
- **Gain de la v2 : +0,001 [−0,023 ; +0,026]**, aucun gain démontré. **La v1 reste en place.**
- Bosch et Forus ont moins de 30 glaucomes chacun : pas d'AUROC par appareil, comme prévu.

**Vérifications faites après lecture, sans nouveau score** : les étiquettes reprennent exactement
la décision majoritaire des auteurs, chaque image a la sienne, et le rapport excavation/papille
mesuré par les experts est bien plus grand chez les « suspects » (médiane 0,60 à 0,65 contre
0,49 à 0,51). Le résultat ne vient donc pas d'un mauvais appariement.

**Lecture** : le gain vu à l'étape 1 sur PAPILA et HYGD ne se retrouve pas sur un site neuf.
L'étiquette est elle-même incertaine : les cinq experts s'accordent peu (kappa par paire de 0,18
à 0,50) et déclarent de 8 à 33 % d'images suspectes. Cela peut expliquer une partie de la baisse,
comme les appareils portables, mais aucune de ces causes n'a été mesurée : le critère reste non
atteint. Comme prévu, aucun réglage n'est essayé sur Chákṣu ; un nouvel essai demanderait un
autre plan et une autre base de test.
