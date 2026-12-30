# Visual Health · fiche produit

**Évaluer et adapter localement un modèle de dépistage de la rétinopathie diabétique.**
Offre de recherche rétrospective, 29 décembre 2026. Aucun usage pour orienter un patient.

## Le problème

Un modèle de dépistage réglé ailleurs ne se comporte pas pareil sur chaque centre. Avec un seuil
fixé d'avance, un centre peut recevoir beaucoup de fausses alertes, ou manquer des cas, selon ses
appareils et sa population. Avant toute étude, le centre doit savoir ce que le modèle ferait sur
ses propres clichés.

## Ce que nous livrons

- **Un rapport agrégé** sur les clichés déjà annotés du centre : pour 100 examens, alertes, fausses
  alertes, cas manqués et examens inexploitables, avec intervalles de confiance.
- **Deux réglages comparés sur les mêmes images** : le seuil d'origine et un seuil propre au centre,
  avec ce que le centre gagne et ce qu'il perd. [Exemple de rapport](EXEMPLE_RAPPORT_SITE.md).
- **Une décision motivée** : poursuivre une étude, garder le réglage d'origine ou arrêter.

Aucun score individuel n'est transmis. Le circuit de soins ne change pas.

## Ce que montre déjà la recherche

| Résultat | Chiffre | Portée |
|---|---|---|
| Fausses alertes du modèle classique K1 face au modèle de fondation figé | Moins sur 3 bases sur 4, à seuil fixé | Bases publiques, par image |
| Seuil propre au site, Paraguay, 719 images | Fausses alertes 160 → 23, cas manqués 6 → 37 | Exploratoire, base déjà lue |
| Calibration du score nettement améliorée par un réglage sur le site | Sur 3 bases sur 5 | Exploratoire |

**Seuil recommandé : le seuil fixé d'avance de K1 (0,0452).** Il est réglé pour manquer le moins de cas possible, au prix de fausses alertes (décision du 30 décembre 2026). Avec un seuil propre au site, le gain sur les fausses alertes se paie en cas manqués : ce seuil n'est pas recommandé ;
un centre qui le demande fixe le compromis **avant** l'analyse. [Résultats détaillés](RESULTATS.md).

## Déroulement

1. Cadre : finalité, responsable de traitement, stockage, durée, accords et délégué à la
   protection des données.
2. Protocole figé avant lecture : critères, appareils, référence, limites acceptables.
3. Analyse sur place, patients séparés en réglage, validation et test.
4. Restitution du rapport agrégé, résultats défavorables compris.

Environ six semaines après autorisations, pour un centre et un appareil. Budget indicatif :
[pilote K1](PILOTE_K1.md).

## Limites

Résultats de recherche sans validation clinique. Pas de dispositif médical marqué CE. Validation
par patient sur une cohorte jamais lue encore à faire. [Contexte](CONTEXTE.md).
