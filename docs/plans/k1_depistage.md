# Plan : le modèle classique K1 comme dépistage, avec un seuil fixé d'avance

**Statut : plan du 24 décembre 2026, proposé, écrit et commité avant tout calcul.** Il mesure
seulement : servir K1 à la place de V demande l'accord de Marc et du tuteur, après le résultat.
Suite des demandes du tuteur du 23 décembre (réduire les fausses alertes, valeur ajoutée face aux
modèles classiques, validation indépendante).

## Pourquoi

Sur les deux bases indépendantes, le modèle classique K1 (ConvNeXt-Tiny réentraîné sur les mêmes
images que la tête servie) fait nettement moins de fausses alertes que le dépistage servi V et que
RETFound-Green adapté (G), à sensibilité 0,90 :

| Base | V | G | K1 |
|---|---:|---:|---:|
| Jichi, moitié « test », pour 100 examens ([résultat](valeur_ajoutee.md)) | 37,9 | | 22,2 |
| MMRDR, pour 100 images ([résultat](adaptation_green.md)) | 27,1 | 21,4 | 6,8 |

Mais dans ces deux mesures, le seuil de chaque modèle est **lu sur la base elle-même** : c'est une
comparaison, pas un dépistage en service. Un dépistage servi a un seuil fixé avant de voir le site.
**La question est donc : avec un seuil fixé d'avance sur la validation EyePACS, comme pour V, K1
garde-t-il une sensibilité suffisante et moins de fausses alertes que V, sur les deux bases ?**

## Ce qui est comparé

- **V** : dépistage servi (`heads/dr_screening_green_head.pt`), inchangé, à son seuil servi
  (sensibilité 0,90 sur la validation EyePACS, `results/decision_dr_screening.json`).
- **K1** : inchangé, les poids évalués sur Jichi et MMRDR (empreinte `3ba3997dfb046538`). **Seuil
  de K1** fixé par ce plan, avant toute mesure : sensibilité 0,90 sur la même validation EyePACS
  (998 images, scores `k1_eyepacs_validation.npz` de l'apprentissage), même méthode que pour V
  (`choose_threshold`, politique « sensitivity »).
- G n'est pas repris : il fait moins bien que K1 sur MMRDR.

## Mesures

Aux seuils fixés ci-dessus, sans aucun réglage sur les bases :

- **MMRDR**, par image (pas d'identifiant patient), les 11 118 photos couleur, « toute
  rétinopathie » = stade 1 à 4 ; IC à 95 % par bootstrap apparié sur les images.
- **Jichi, moitié « test »** (1 370 patients), par patient : score moyen par œil, puis maximum des
  deux yeux (comme le rapport du 20 décembre), seuil appliqué à ce score pour les deux modèles ; IC
  à 95 % par bootstrap apparié sur les patients.
- Pour chacun : sensibilité, spécificité, fausses alertes pour 100 (images ou examens), cas ratés
  pour 100. Bootstrap : 1 000 tirages, graine 42. Les scores de K1 sont ceux déjà calculés
  (Jichi le 20 décembre, MMRDR le 23), vérifiés par leurs clés et l'empreinte de K1.

**Critères, sur chacune des deux bases :**

- **Condition d'usage** : borne basse de la sensibilité de K1 ≥ 0,80, le critère du dépistage servi.
- **Fausses alertes** : fausses alertes pour 100 de K1 − V, **borne haute < 0**.

| Résultat | Ce qu'on pourra écrire | Conséquence |
|---|---|---|
| Les deux critères atteints sur les deux bases | « avec un seuil fixé d'avance, le modèle classique garde la sensibilité du dépistage servi et réduit les fausses alertes sur deux bases indépendantes » | Proposer K1 comme dépistage servi, après accord ; V reste le socle des autres usages |
| Fausses alertes réduites, condition d'usage ratée sur une base | « K1 réduit les fausses alertes, mais son seuil doit être adapté au site » | K1 seulement avec un seuil adapté au site |
| Fausses alertes non réduites sur une base | « pas de réduction démontrée en service » | V reste servi |

## Ce que ce plan ne montrera pas

- **Pas de preuve sur une base jamais lue** : Jichi et MMRDR ont déjà servi à mesurer K1 (AUROC et
  fausses alertes à seuil lu sur place). Ce qui est nouveau, c'est le seuil fixé d'avance ; le
  statut est « externe exposé ». Une base jamais lue reste nécessaire avant tout usage clinique.
- Aucune comparaison directe aux systèmes autorisés.
- K1 est un réseau propre au dépistage de la rétinopathie : la carte de lésions, la qualité d'image
  et les autres indications restent sur RETFound-Green. Servir K1 ferait deux réseaux à maintenir.
- Une seule recette et une graine pour K1.

## Exécution

1. Commit de ce plan.
2. Script et tests, commités avant le calcul.
3. Passage unique sur le PC, publié tel quel ; aucun réglage après lecture.
