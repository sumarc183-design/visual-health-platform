# Visual Health : adaptation, fausses alertes, valeur ajoutée et validation indépendante (décembre 2026)

**Questions posées le 23 décembre 2026, décisions du 29 décembre.** V désigne la référence publiée (Green
figé). K1 est retenu pour la version de recherche ; V reste le comparateur.

## En bref

- Sur MMRDR, le modèle classique réentraîné dépasse Green adapté et Green figé.
- Au seuil fixé, K1 réduit les fausses alertes sur trois bases sur quatre face à V.
  Au Paraguay il repère plus de cas et alerte davantage.
- Modifier le seuil de K1 au Paraguay a entraîné 31 omissions supplémentaires sur les
  719 images de test. L’étude du compromis constitue le cœur du [pilote proposé](PILOTE_K1.md).
- Les comparaisons en dermoscopie n’établissent ni supériorité ni équivalence de PanDerm.

## 1. Adaptation directe de RETFound-Green

J'ai réentraîné tous les poids de RETFound-Green (G), avec les mêmes images que le dépistage précédent
(V) et la même recette que le modèle classique (K1).

- Sur cinq bases déjà lues, G gagne +0,035 d'AUROC sur V : l'étape suivante était autorisée.
- Sur MMRDR (Chine, 11 118 images, jamais lue) : AUROC 0,906 pour G, 0,866 pour V, **0,954 pour
  K1**. G réduit les fausses alertes d'environ un cinquième (27,1 → 21,4 pour 100 images à
  sensibilité 0,90), sous le seuil fixé d'avance (+0,095 de spécificité au lieu de +0,10). Les deux critères ne sont pas atteints : G n'est pas retenu.

[Plan et résultats](plans/adaptation_green.md)

## 2. Réduction des faux positifs

J'ai mesuré K1 comme un vrai dépistage, avec un seuil fixé d'avance sur EyePACS, comme pour V.

| Base | Statut | Fausses alertes pour 100, V → K1 | Sensibilité, V → K1 |
|---|---|---|---|
| MMRDR (Chine) | déjà lue | 28,9 → 21,8 | 0,910 → 0,962 |
| Jichi (Japon) | déjà lue | 28,6 → 23,3 | 0,827 → 0,906 |
| SUSTech-SYSU (Chine) | jamais lue | 11,6 → 8,9 | 0,978 → 0,993 |
| Paraguay | jamais lue | **17,4 → 21,7** | 0,908 → 0,977 |

Après réglage **des deux modèles** sur 718 images du Paraguay, K1 donne 3,2 fausses alertes
pour 100 contre 13,6 pour V sur les 719 autres images. Sensibilités respectives de 0,898 et 0,884.

En comparant **K1 à lui-même** sur ces mêmes 719 images, le seuil local réduit les fausses
alertes de 160 à 23 et porte les omissions de 6 à 37. La sensibilité passe de 0,983 à 0,898.
[Comparaison appariée exploratoire](../results/k1_paraguay_apparie.json) sur une base déjà lue,
sans identifiant patient. Aucune taille universelle de lot de réglage n’en découle.

[K1 comme dépistage](plans/k1_depistage.md), [Paraguay](plans/k1_paraguay.md),
[seuil recalé](plans/k1_paraguay_seuil_local.md)

## 3. Valeur ajoutée face aux modèles classiques

- **Rétine.** Sur MMRDR, Green adapté reste derrière K1. Le résultat au Paraguay dépend
  du seuil retenu. MMRDR et Jichi étaient déjà connues lors de la comparaison des seuils.
- **Face aux produits autorisés** (IDx-DR, EyeArt, Medios), sur leur critère (rétinopathie à
  adresser) : K1 atteint leur niveau publié sur SUSTech-SYSU (sensibilité 0,982, spécificité
  0,921), pas sur les trois autres bases (spécificité 0,70 à 0,77). Ce n'est pas une comparaison
  directe : les patients ne sont pas les mêmes.
- **Peau, résultat incertain.** Sur DERM12345 (Turquie, 400 mélanomes),
  PanDerm figé fait 0,947 d'AUROC du mélanome, le modèle classique réentraîné 0,929 : écart +0,017
  [−0,007 ; +0,043], non démontré. À sensibilité 0,90, PanDerm donne moins de fausses alertes (13,8
  contre 22,3 pour 100 lésions non mélaniques, sans verdict) ([plan et résultat](plans/valeur_ajoutee_peau.md)).
- **Peau, démonstration sur une base jamais lue : non démontrée.** Pour le démontrer, j'ai pris
  17 671 dermoscopies ISIC jamais lues (1 876 mélanomes), avec un critère fixé d'avance : moins de
  fausses alertes à sensibilité égale. Résultat : 23,8 contre 24,9 pour 100 non-mélanomes, écart
  −1,0 [−4,0 ; +1,9] ; AUROC du mélanome 0,915 contre 0,918. L'avantage vu sur DERM12345 ne se
  retrouve pas, et le modèle classique classe mieux l'ensemble des classes (sans verdict). L’intervalle reste compatible avec un gain ou une perte
  ([plan et résultat](plans/valeur_ajoutee_peau_isic_inedit.md)).

[À adresser](plans/k1_a_adresser.md), [valeur commerciale](VALEUR_COMMERCIALE.md)

## 4. Validation indépendante sur une base préservée

BRSET étant payante, je l'ai remplacée par des bases publiques jamais utilisées dans le projet :
MMRDR (Chine), SUSTech-SYSU (Chine) et une base du Paraguay. Chaque remplacement a été écrit dans
le plan avant toute lecture, et aucune image de ces bases n'a servi à régler un modèle avant sa
mesure. Limite : aucune ne donne d'identifiant patient, la mesure est donc faite par image.

## État de la version candidate

- K1 utilise un seuil de 0,0452 pour toute rétinopathie, le seuil recommandé (30 décembre). Un seuil local proposé reste inactif
  sans validation séparée et objectifs explicites. Le seuil patient est indépendant du seuil image.
- Le repère de grade ≥ 2 par image utilise le maximum entre le seuil de dépistage appliqué
  et 0,12929. La carte Green ne décrit pas le calcul de K1.
- [Par patient](plans/k1_par_patient.md), la règle B de K1 améliore sa spécificité par rapport
  à sa règle A sur DeepDRiD (+0,184, IC à 95 % de +0,131 à +0,248). Face à V en règle B,
  sa sensibilité passe de 0,917 à 0,985 et sa spécificité de 0,577 à 0,319.
  K1 signale 443 patients sur 500, dont 111 à tort. Sur Messidor-2, sa sensibilité est de
  0,931 et sa spécificité de 0,412. Ces bases ont déjà servi au projet.

## Huit décisions du 29 décembre

Les huit propositions préparées pour le jalon J60 ont été validées le 29 décembre.

| Question | Décision |
|---|---|
| Modèle de référence | Conserver V comme comparateur et retenir K1 pour la recette de recherche |
| Seuil local | Fixer les limites d’alertes, d’omissions et de refus avec le site avant toute analyse. Précisé le 30 décembre : le seuil recommandé est le seuil fixé d’avance, qui manque le moins de cas au prix de fausses alertes |
| Grade ≥ 2 | Conserver le repère exploratoire par image sans consigne d’orientation |
| Patient | Exiger les deux yeux et les contrôles de qualité, réserver toute revendication à une nouvelle cohorte |
| Troisième indication | Retenir le glaucome pour démontrer la modularité, en local uniquement |
| Premier pilote | Évaluation rétrospective de K1 sur un site ([pilote](PILOTE_K1.md)) ; la qualité des clichés vient ensuite |
| Pistes sans données | Clôturées à J90 ; reprise seulement si une réponse arrive |
| Diffusion | Limiter le livrable à la recherche et vérifier les droits sur chaque fichier avant partage |

Faute de cohorte autorisée, la confirmation indépendante par patient et le grade ≥ 2 par
patient seront indiqués comme non évalués à J90. [Synthèse](NOTE_SYNTHESE_J90.md).
