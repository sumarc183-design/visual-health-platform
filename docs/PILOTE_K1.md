# Évaluer K1 sur les clichés d’un centre de dépistage

**Proposition de pilote rétrospectif · 31 décembre 2026 · À discuter avec le site**

Un centre de dépistage du diabète veut savoir combien de cas K1 manquerait sur ses clichés, et
combien d'examens sains il enverrait en relecture. **Seuil recommandé : le seuil fixé d'avance de K1 (0,0452).** Il est réglé pour manquer le moins de cas possible, au prix de fausses alertes (décision du 30 décembre 2026). Un seuil propre au
centre peut être mesuré en comparaison, à sa demande ; il n'est pas recommandé. L’équipe de recherche
remet un rapport agrégé au responsable du centre. Le circuit de soins ne change pas.

## Ce que le centre pourra décider

Poursuivre une étude de K1 au seuil recommandé, ou arrêter. Le rapport donne, pour
100 examens, les alertes, les fausses alertes, les cas manqués et les examens inexploitables.
Il précise les effectifs et les intervalles de confiance par appareil. Pour estimer le temps
de relecture, le centre renseigne la durée réellement observée et le traitement des refus.

## Exemple de lecture du rapport

Au Paraguay, 718 clichés ont servi au réglage. Voici les résultats de K1 sur les **719 autres
images**, dont 363 positives, pour toute rétinopathie. Chaque ligne utilise les mêmes images.

| Seuil | Sensibilité | Spécificité | Fausses alertes | Cas manqués |
|---|---:|---:|---:|---:|
| Recommandé, fixé sur EyePACS à 0,0452 | 98,35 % | 55,06 % | 160 | 6 |
| Réglé localement à 0,38964 | 89,81 % | 93,54 % | 23 | 37 |

Au seuil recommandé, K1 manque 6 cas sur 363. Le seuil local éviterait 19,05 fausses alertes
pour 100 images (IC à 95 % de 16,27 à 21,97), mais ajouterait 4,31 omissions (2,92 à 5,84). Le centre doit définir avant l’analyse
quelle perte il juge acceptable. [Calcul exploratoire](../results/k1_paraguay_apparie.json)
sur une base déjà examinée, sans identifiant patient. Aucune extrapolation au centre.

## Conditions et déroulement

1. **Avant accès**, définir par écrit la finalité, le responsable de traitement, les personnes
   habilitées, le stockage, la durée de conservation et l’effacement. Obtenir les accords
   institutionnels et la revue du délégué à la protection des données. Convenir des droits
   sur les clichés et les résultats. Identifier le référent clinique.
2. **Avant lecture**, fixer les critères d’inclusion, les appareils, la référence annotée,
   l’arbitrage des désaccords, les comparateurs et la précision recherchée. Dimensionner
   les effectifs positifs et négatifs avec le site. Fixer la sensibilité minimale, les maxima
   de fausses alertes, d’omissions et de refus, les marges et la règle sur les intervalles.
3. **Sur place**, attribuer un pseudonyme stable par patient et identifier œil et appareil.
   Séparer par patient les lots de réglage, de validation et de test. Vérifier les doublons
   et les exclusions. Figer les versions, les paramètres et le plan avant le test unique.
4. **Comparer** V et K1 sur les mêmes examens, puis les deux seuils de K1 sur les mêmes images.
   Isoler le repère exploratoire de grade ≥ 2 par image. La règle patient pour toute rétinopathie
   exige deux yeux exploitables et garde son propre seuil. Le recalage par image ne la valide pas.
   Rééchantillonner les patients entiers. Compter séparément les refus et les dossiers incomplets.
5. **Restituer** la méthode, les résultats défavorables, les limites et la décision motivée.
   Si un critère manque, si les lots se recoupent ou si l’effectif est insuffisant, suspendre
   la conclusion. Revenir aux paramètres antérieurs, documenter l’écart et convenir de la suite.
   Aucune transmission de score individuel ni utilisation pour orienter un patient.

## Budget indicatif à discuter

Pour un centre et un appareil, en supposant les données déjà annotées et disponibles sur place,
prévoir six semaines après autorisations. Montants indicatifs en euros hors taxes.

| Poste | Hypothèse | Montant |
|---|---|---:|
| Préparation, contrôles et analyse | 7 jours à 450 € (tarif d'analyse) | 3 150 € |
| Revue clinique | 8 heures à 120 € | 960 € |
| Restitution et documentation | 2 jours à 500 € (tarif de restitution, rendez-vous compris) | 1 000 € |
| Réserve pour reprises techniques | 20 % du sous-total | 1 022 € |
| **Total estimatif** | **Hors collecte, annotation et hébergement** | **6 132 €** |

Les tarifs et le délai restent à négocier. Aucun partenaire engagé ni devis accepté.
Une utilisation médicale nécessiterait une évaluation clinique et un parcours réglementaire
à déterminer pour la destination prévue. [Contexte](CONTEXTE.md) · [Guide technique](ADAPTATION_SITE.md).
