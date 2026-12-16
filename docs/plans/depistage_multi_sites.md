# Plan : tête de dépistage de la rétinopathie apprise sur plusieurs sites

**Statut : proposé et validé par Marc le 16 décembre 2026, avant tout calcul. Analyse courte sur
données déjà sur le poste, EXPLORATOIRE : toutes les bases ci-dessous ont déjà été lues.**

## Pourquoi

La tête servie (`predict.py --dr-screening`) n'est apprise que sur RFMiD et EyePACS. Deux défauts
mesurés : beaucoup de fausses alertes (spécificité de 0,41 à 0,48 sur Messidor-2, IDRiD et
DeepDRiD) et un seuil qui ne tient pas au Maroc (FDR26, sensibilité 0,621). Question : apprendre
sur plus de sites améliore-t-il le classement et la tenue du seuil sur un site jamais vu ?

## Données (représentations RETFound-Green 392 px déjà en cache, rien à télécharger)

| Base | Images | Rôle |
|---|---|---|
| RFMiD (entraînement officiel), EyePACS (4/5 des patients) | comme la tête servie | toujours en apprentissage |
| Messidor-2, IDRiD, DeepDRiD, FDR26 | 1 744, 516, 2 000, 2 999 | laissées de côté à tour de rôle, **comptent dans les critères** |
| DDR | 12 522 | laissée de côté aussi, **rapportée sans compter** (vue par Green en pré-entraînement) |

Étiquette : « toute rétinopathie » (stade ≥ 1). APTOS est écarté (format d'image lié au
diagnostic), ODIR aussi (étiquettes de rétinopathie qui se transposent mal).

## Méthode (fixée avant calcul)

1. **Un site laissé de côté à la fois** : apprentissage sur toutes les autres bases, mesure sur
   ce site. Les images d'apprentissage presque identiques à une image du site (cosinus ≥ 0,999)
   sont retirées ; leur nombre est publié.
2. **Deux variantes** : « réunies » (bases mises bout à bout) et « équilibrées » (1 000 images
   tirées par base et par classe, avec remise si besoin). Tête standard du projet (`fit_head`,
   graine 42), aucun autre réglage.
3. **Variante retenue** : la meilleure moyenne d'AUROC sur les quatre sites qui comptent.
4. **Seuil** : dans chaque base d'apprentissage, 15 % des groupes (patients, examens ou doublons)
   sont gardés hors de l'apprentissage (validation officielle pour RFMiD ; celle de la tête
   servie pour EyePACS). Seuil le plus strict dont la sensibilité **moyenne entre ces bases**,
   chacune de même poids, atteint 0,90. Il n'utilise jamais le site laissé de côté.
5. **Comparaison** avec la tête et le seuil servis, mêmes images. Bootstrap apparié par groupes
   (1 000 tirages, graine 42) ; pour les moyennes, les sites sont tirés séparément puis moyennés.

## Critères (pour la variante retenue ; tous nécessaires pour passer à un test final)

- **A.** Gain moyen d'AUROC sur les quatre sites : borne basse de l'IC à 95 % > 0.
- **B.** Aucun des quatre sites ne perd plus de 0,01 d'AUROC (valeur ponctuelle).
- **C.** Moins de fausses alertes : gain moyen de spécificité, à sensibilité 0,90 mesurée sur le
  site lui-même, borne basse > 0.
- **D.** Seuil transporté : borne basse de la sensibilité ≥ 0,80 sur au moins trois sites sur
  quatre (comme la tête servie aujourd'hui).

Rapportés sans critère : sensibilité et spécificité par site au seuil transporté, sensibilité
« à adresser » (stade ≥ 2), résultats sur DDR, autre variante.

## Conséquences prévues

- **Tous atteints** : rien n'est servi. Un second plan fige la tête et demande un passage unique
  sur une base jamais lue (BRSET ou mBRSET, accès PhysioNet à demander par Marc).
- **Sinon** : la tête servie reste en place, le résultat est écrit tel quel, sans nouvel essai de
  réglage sur ces bases.
- Dans tous les cas, les confirmations externes déjà publiées restent celles de la tête servie.

## Biais et limites déclarés

- Les quatre sites ont déjà été lus ; les défauts qui motivent l'essai viennent d'eux.
- Choisir entre deux variantes sur les mêmes sites rend le résultat retenu un peu optimiste.
- Les IC ne reflètent pas la variabilité entre entraînements, ni le petit nombre de sites.
- DeepDRiD et DDR viennent de Chine ; FDR26 utilise l'échelle ALFEDIAM, pas l'ICDR. FDR26 compte
  83 % de rétinopathies : sa spécificité repose sur 504 images.
- La spécificité du critère C suppose un seuil réglé sur le site ; elle mesure le classement,
  pas la performance au seuil transporté.
- DDR domine « réunies » par sa taille, d'où la variante « équilibrées ».
- Droits : recherche non commerciale (Messidor-2, DDR) ; réserve d'EyePACS déjà écrite dans
  [DROITS_DONNEES.md](../DROITS_DONNEES.md). Aucune donnée par image n'est publiée.

## Exécution

`python scripts/depistage_multi_sites.py --plan-valide 2026-12-16`, passage unique, rapport
`results/depistage_multi_sites.json`.
