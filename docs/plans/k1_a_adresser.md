# Plan : K1 sur le critère des produits autorisés, la rétinopathie à adresser (repère)

**Statut : plan du 24 décembre 2026, écrit et commité avant tout calcul ; repère exploratoire.**
Suite de la [note de valeur commerciale](../VALEUR_COMMERCIALE.md) : les produits autorisés (IDx-DR,
EyeArt, Medios) publient leur sensibilité et leur spécificité pour la rétinopathie **à adresser**,
alors que K1 et le dépistage servi (V) ont été mesurés pour **toute** rétinopathie
([K1 comme dépistage](k1_depistage.md)). Ce plan mesure K1 et V sur le critère des produits, avec le
protocole de la [comparaison du 18 décembre](comparaison_existant.md).

## Mesures

- **Modèles et seuils**, sans aucun réglage :
  - **A** : seuils déjà fixés pour « toute rétinopathie » sur la validation EyePACS (V 0,124, K1
    0,045), ceux qui seraient servis ;
  - **B** : pour chaque modèle, seuil fixé maintenant sur la même validation EyePACS (998 images),
    sensibilité 0,90 pour « à adresser » (stade EyePACS ≥ 2), même méthode (`choose_threshold`).
- **À adresser** = stade ≥ 2 (rétinopathie modérée ou plus). Sensibilité sur les cas à adresser ;
  spécificité sur les cas sans rétinopathie à adresser (stades 0 et 1) et, à côté, sur ceux sans
  aucune rétinopathie (stade 0), avec leurs dénominateurs ; adressés pour 100.
- **Bases**, les trois du plan K1, dont les scores existent déjà :
  - MMRDR, 11 118 images, par image (pas d'identifiant patient) ;
  - Jichi, moitié « test », 1 370 patients, par patient, règle A du 18 décembre : patient adressé
    si une de ses images dépasse le seuil, stade du patient = stade maximal ;
  - SUSTech-SYSU, par image, échelle ICDR ; les images de stade 5 (cicatrices de laser, déjà
    traitées) sont **exclues**, comme dans les études des produits, et leur nombre est publié.
- IC à 95 % par bootstrap apparié sur les unités (1 000 tirages, graine 42).

**Lecture, fixée maintenant** : sur une base, K1 est dit « au niveau des repères publiés » si la
borne basse de sa sensibilité « à adresser » est d'au moins 0,87 et la borne basse de sa spécificité
(stades 0 et 1) d'au moins 0,85, la plus basse des spécificités publiées (EyeArt). Sinon, l'écart
est publié tel quel.

## Ce que ce plan ne montrera pas

- **Pas une comparaison directe** : autres patients, autres appareils, autres lecteurs ; IDx-DR
  décide par patient, EyeArt par œil, ici par image sur MMRDR et SUSTech-SYSU.
- Les trois bases ont déjà servi à mesurer K1 (« toute rétinopathie ») : statut externe exposé.
- Le seuil B n'est pas servi ; le servir demanderait un accord.

## Exécution

1. Commit de ce plan.
2. Script et tests, commités avant le calcul.
3. Passage unique sur le PC, publié tel quel.

## Résultat (passage unique du 24 décembre 2026, repère exploratoire)

Lancé une seule fois, sur `44bbf2e` (dépôt propre). Fichier : `results/k1_a_adresser.json`. Seuils
fixés sur la validation EyePACS : A (« toute rétinopathie ») V 0,124, K1 0,045 ; B (« à adresser »)
V 0,156, K1 0,129. SUSTech-SYSU : 68 images de stade 5 exclues.

Sensibilité « à adresser » [IC 95 %] / spécificité sur les stades 0 et 1 [IC 95 %] :

| Base | V, seuil A (servi) | K1, seuil A | V, seuil B | **K1, seuil B** |
|---|---|---|---|---|
| MMRDR, 3 237 / 7 881 images | 0,930 / 0,451 | 0,970 / 0,537 | 0,904 / 0,546 | **0,946** [0,938 ; 0,954] / **0,705** [0,695 ; 0,715] |
| Jichi « test », 195 / 1 175 patients | 0,985 / 0,479 | 0,969 / 0,506 | 0,974 / 0,568 | **0,964** [0,934 ; 0,986] / **0,696** [0,670 ; 0,722] |
| SUSTech-SYSU, 496 / 655 images | 0,988 / 0,759 | 0,996 / 0,800 | 0,984 / 0,843 | **0,982** [0,969 ; 0,994] / **0,921** [0,898 ; 0,941] |

- **Lecture fixée d'avance** : K1 au seuil B est « au niveau des repères publiés » sur
  **SUSTech-SYSU** (bornes basses 0,969 et 0,898, au-dessus de 0,87 et 0,85). Pas sur MMRDR ni Jichi
  (spécificité vers 0,70). V n'y est sur aucune base.
- Avec le seuil « à adresser », K1 adresse 40 à 48 patients ou images pour 100, contre 51 à 59 pour V
  au même seuil et 56 à 66 au seuil servi.
- Ce que ça ne dit pas : autres patients que les études des produits ; MMRDR et SUSTech-SYSU par
  image, les produits par patient ou par œil ; bases déjà lues pour K1. Le seuil B n'est pas servi.
