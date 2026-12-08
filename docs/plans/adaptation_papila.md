# Plan : adapter le seuil du glaucome à un nouveau site (PAPILA)

**Statut : proposé et validé par Marc le 8 décembre 2026, avant tout calcul.** Ce plan n'a pas
été soumis au tuteur avant le calcul. Suite du [plan glaucome](glaucome.md) et de
l'[adaptation du seuil sur FDR26](adaptation_fdr26.md).

## Pourquoi

Sur PAPILA (Espagne), la tête glaucome classe les yeux (AUROC 0,828 [0,770 ; 0,886]), mais son
seuil, choisi sur AIROGS, n'y marche pas : sensibilité 0,287, spécificité 0,991. Sur FDR26,
recaler le seuil du dépistage sur les patients du site a suffi. Question : est-ce aussi le cas
pour le glaucome, avec une base beaucoup plus petite ?

## Ce qui est déjà connu (déclaré)

Les résultats du 27 novembre sur PAPILA ont été lus : AUROC, sensibilité et spécificité au
seuil gelé. On sait donc que le seuil adapté sera plus bas, et que la spécificité baissera. Le
modèle et la tête ne changent pas ; seul le seuil est choisi. Aucun seuil n'a encore été
choisi sur PAPILA.

## Méthode (fixée avant calcul)

- **Données** : analyse principale du 27 novembre, yeux suspects exclus : 420 yeux, 87
  glaucomes, 210 patients. Embeddings RETFound du cache, tête locale inchangée.
- **Contrôle avant toute analyse** : le script doit retrouver l'AUROC, la sensibilité et la
  spécificité du 27 novembre au seuil gelé ; sinon il s'arrête.
- **Deux moitiés croisées** : patients séparés en deux moitiés (A et B), stratifiées selon la
  présence d'au moins un œil glaucomateux, graine 42. Le seuil choisi sur A est appliqué à B,
  celui choisi sur B est appliqué à A. Chaque œil est ainsi jugé par un seuil choisi sans son
  patient, et les 87 glaucomes comptent. Une seule moitié « test », comme sur FDR26, n'aurait
  laissé qu'une quarantaine de glaucomes.
- **Règle de choix du seuil** : celle du seuil gelé : le plus grand seuil qui donne une
  sensibilité d'au moins 0,90 sur la moitié de réglage, par œil.
- **Mesure** : sensibilité et spécificité sur l'ensemble des yeux, au seuil adapté et au seuil
  gelé (mêmes yeux). IC à 95 % par bootstrap sur les patients (1 000 tirages, graine 42), les
  deux seuils restant fixes.

## Critères

- **Principal** : au seuil adapté, borne basse de la sensibilité ≥ 0,80 (comme sur FDR26).
- **Secondaire** : spécificité rapportée, sans critère.
- **Descriptif, combien de patients faut-il ?** Seuil choisi sur 25, 50 et 100 patients tirés
  au hasard, mesuré sur tous les autres (500 tirages chacun, graine 42). Pour chaque taille :
  sensibilité médiane, intervalle de 5 à 95 %, spécificité médiane, part des tirages de
  sensibilité ≥ 0,80. Un tirage sans glaucome ne donne pas de seuil : il compte comme un échec.

## Conséquences prévues

- **Critère atteint** : la note J90, `docs/ADAPTATION_SITE.md` et la note sur la 3e indication
  citent le résultat, avec le prix en spécificité.
- **Non atteint** : le recalage n'est pas démontré sur cette base ; c'est écrit tel quel dans
  les mêmes documents.
- Dans les deux cas, le seuil servi par `predict.py --glaucoma` et son avertissement **ne
  changent pas**, et aucun autre découpage, seuil ou cible n'est essayé ensuite.

## Biais et limites déclarés

- **Peu de glaucomes** (87) : avec une sensibilité réelle de 0,88, la borne basse serait
  proche de 0,80. Un échec du critère ne prouverait pas que le recalage ne marche pas.
- L'IC ne tient pas compte de l'incertitude sur le choix du seuil ; la partie descriptive la
  montre.
- Un seul centre et un seul appareil ; suspects exclus, alors qu'un usage réel en verrait.
- Les résultats au seuil gelé étaient connus avant ce plan.
- Passage unique : le rapport `results/adaptation_papila.json` n'est jamais réécrit.

## Résultat (passage unique du 8 décembre 2026)

`scripts/adaptation_papila.py`, rapport `results/adaptation_papila.json`. Chiffres du
27 novembre retrouvés au seuil gelé. Deux moitiés de 105 patients (42 et 45 glaucomes).

| 420 yeux, 87 glaucomes | Seuils adaptés (0,0018 et 0,0005) | Seuil gelé (0,0626) |
|---|---|---|
| **Sensibilité** | **0,874 [0,802 ; 0,941]** | 0,287 [0,185 ; 0,409] |
| Spécificité | 0,435 [0,371 ; 0,500] | 0,991 [0,981 ; 1,000] |

**Critère atteint, de justesse** : borne basse 0,802 ≥ 0,80. Plus d'un œil sain sur deux est
alors signalé. Les seuils choisis sur les deux moitiés diffèrent d'un facteur 3,5 : avec une
quarantaine de glaucomes, le seuil reste instable.

| Patients annotés | Sensibilité médiane [5 % ; 95 %] | Spécificité médiane | Tirages ≥ 0,80 |
|---|---|---|---|
| 25 | 0,879 [0,598 ; 0,988] | 0,47 | 73 % |
| 50 | 0,887 [0,698 ; 0,985] | 0,42 | 81 % |
| 100 | 0,904 [0,756 ; 0,980] | 0,41 | 89 % |

Lecture : 100 patients ne suffisent pas toujours ici, contre 99 % des tirages sur FDR26. Ce qui
compte est le nombre de cas positifs, plus rares sur PAPILA.
