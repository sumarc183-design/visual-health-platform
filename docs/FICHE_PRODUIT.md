# Visual Health · fiche produit

**Savoir, sur vos propres clichés, combien de cas un modèle de dépistage de la rétinopathie
diabétique manquerait, et ce que cela coûte en relecture.**
Offre d'évaluation rétrospective, 31 décembre 2026. Aucun usage pour orienter un patient.
[Version PDF d'une page](supports/fiche_produit.pdf).

## Le problème

Un modèle de dépistage réglé ailleurs ne se comporte pas pareil dans chaque centre. Selon les
appareils et la population, il peut manquer des cas ou multiplier les fausses alertes. Avant
toute étude, le centre doit savoir ce que le modèle ferait sur ses propres clichés.

## Ce que nous livrons

- **Un rapport agrégé** sur les clichés déjà annotés du centre, au seuil recommandé. Pour 100
  examens, il donne les alertes, les cas manqués, les fausses alertes et les examens
  inexploitables, avec leurs intervalles de confiance, par appareil quand il est connu.
- **La charge de relecture chiffrée** : combien d'examens sains partiraient en relecture pour
  ne manquer presque aucun cas.
- **Une décision motivée** : poursuivre une étude ou arrêter. Les résultats défavorables sont
  restitués comme les autres. [Exemple de rapport](EXEMPLE_RAPPORT_SITE.md).

Aucun score individuel n'est transmis. Le circuit de soins ne change pas.

## Seuil recommandé : manquer le moins de cas possible

Le modèle K1 est réglé d'avance pour ne pas manquer de cas, au prix de fausses alertes (seuil
0,0452, décision du 30 décembre 2026). Sur quatre bases externes publiques :

| Base | Cas repérés (sensibilité) | Fausses alertes pour 100 |
|---|---:|---:|
| MMRDR (Chine), 11 118 images | 96,2 % | 21,8 images |
| Jichi (Japon), 1 370 patients | 90,6 % | 23,3 examens |
| SUSTech-SYSU (Chine), 1 219 images | 99,3 % | 8,9 images |
| Paraguay, 1 437 images | 97,7 % | 21,7 images |

Ce choix a un prix : la spécificité (0,56 à 0,83) reste sous celle des produits autorisés, qui
visent un autre critère (rétinopathie à adresser). L'évaluation dit au centre si ce compromis lui
convient. À sa demande, un seuil propre au centre peut être mesuré en comparaison : il réduit les
fausses alertes en manquant plus de cas, et il n'est pas recommandé.
[Résultats détaillés](RESULTATS.md).

## Pourquoi nous

- **Une méthode vérifiable** : plan et critères fixés avant la lecture, calcul en un seul
  passage, résultats publiés même en échec.
- **Sur place, sans carte graphique** : environ 0,15 s par image en traitement par lots sur un
  ordinateur ordinaire, préparation comprise (4 à 7 s pour une image seule dans la démo). Les
  images ne quittent pas le centre.
- **Une même chaîne pour d'autres indications** : peau en dermoscopie, glaucome en démonstration.

## Déroulement

1. Cadre : finalité, responsable de traitement, stockage, durée, accords et délégué à la
   protection des données.
2. Protocole figé avant lecture : critères, appareils, référence, limites acceptables.
3. Analyse sur place, patients séparés.
4. Restitution du rapport agrégé, résultats défavorables compris.

Environ six semaines après autorisations, pour un centre et un appareil. Budget indicatif :
[pilote K1](PILOTE_K1.md).

## Contact

Marc Su · [sumarc183@gmail.com](mailto:sumarc183@gmail.com). Pour une collaboration de recherche :
[Marc.Su@etu.univ-paris1.fr](mailto:Marc.Su@etu.univ-paris1.fr) (Université Paris 1 Panthéon-Sorbonne).

## Limites

Résultats de recherche sans validation clinique. Pas de dispositif médical marqué CE. La
validation par patient sur une cohorte jamais lue reste à faire. [Contexte](CONTEXTE.md).
