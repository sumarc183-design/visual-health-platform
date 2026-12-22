# Réduire les fausses alertes du dépistage : proposition

**Statut : proposition du 22 décembre 2026, non figée.** Rien n'est calculé. Le choix d'une piste
et son critère sont à valider avant tout calcul ; le plan retenu sera alors commité, puis évalué
une seule fois sur une base jamais lue.

**Décision du 22 décembre 2026** : on a décidé de poursuivre la **piste B** directement, sans la
piste C. Plan : [une tête plus riche sur le socle figé](tete_riche.md), commité avant tout calcul.
Résultat du 22 décembre (étape 1, exploratoire) : gain moyen d'AUROC de +0,002 sur cinq bases déjà
lues, sous la règle de +0,02 ; la piste B s'arrête, la tête servie reste V.

## Pourquoi

C'est l'écart principal mesuré face à l'existant :

| Comparaison | Notre dépistage | Existant |
|---|---|---|
| Modèle classique réentraîné, Jichi, à sensibilité 0,90 ([résultat](valeur_ajoutee.md)) | 37,9 fausses alertes pour 100 examens | 22,2 (16,1 adapté au centre) |
| Systèmes autorisés, sur leur critère ([repères](comparaison_existant.md)) | spécificité 0,43 à 0,62 | 0,85 à 0,91 dans leurs études |

À sensibilité égale, le classement du modèle servi (AUROC 0,803 sur Jichi) est moins bon. Déplacer
le seuil ne suffit donc pas : sur FDR26, le seuil recalé rattrape la sensibilité (0,874) avec une
spécificité de 0,37 ([adaptation au site](adaptation_fdr26.md)).

## Pistes

| Piste | Ce qui change | Ce qu'on sait déjà | Limite principale |
|---|---|---|---|
| **A. Modèle classique réentraîné** (K1, puis adapté au centre) | Le réseau entier est appris, à la place du modèle figé | Meilleur sur Jichi : AUROC 0,906, 0,922 adapté avec tous les patients du centre | Abandonne le socle figé commun aux trois indications : chaque indication demanderait son propre réseau et son calcul |
| **B. Socle figé, tête plus riche** (petit réseau sur les représentations, ou adaptation légère de Green) | La tête, pas le modèle de fondation | K3 (DINOv2-B figé, tête linéaire) fait comme V : la tête linéaire n'est pas seule en cause, rien ne garantit un gain | Gain incertain ; mêmes données d'apprentissage que la tête servie |
| **C. Viser la rétinopathie à adresser** (modérée ou plus, ou œdème maculaire) | La cible, donc le seuil | C'est le critère des systèmes autorisés ; notre sensibilité y est déjà de 0,94 à 0,98 par patient | **Décision médicale** : les formes légères ne seraient plus signalées. Demande un avis médical écrit |
| **D. Seuil adapté au site, sans changer le modèle** | Le seuil seulement | Mesuré sur FDR26, PAPILA, HYGD | Ne réduit pas les fausses alertes à sensibilité égale (voir plus haut) ; utile seulement en complément |

**Ma proposition** : C, puis B si C ne suffit pas. C ne demande aucun nouvel apprentissage et
répond au critère des produits existants. B garde le socle commun. A reste la référence à battre.

**Contrainte commune à toutes les pistes** : la tête servie et K1 ont appris en partie sur EyePACS,
dont le règlement réserve l'usage à la compétition ([droits](../DROITS_DONNEES.md)). Un usage
commercial demanderait de réapprendre sur des données dont l'usage est permis, quelle que soit la
piste.

## Règles, quelle que soit la piste

- **Évaluation sur BRSET seulement**, base jamais lue par le projet. Messidor-2, DeepDRiD, FDR26,
  IDRiD et Jichi ont déjà été lues : elles ne servent qu'au développement, jamais de preuve.
- **Critère proposé** (à valider) : sur BRSET, par patient, à sensibilité égale à celle du modèle
  servi (borne basse ≥ 0,80), spécificité au moins **+0,10** au-dessus du modèle servi, borne
  basse de l'écart > 0.
- **Le plan BRSET reçoit un ajout daté avant tout accès aux données**, pour y inscrire la piste
  retenue. Aucun ajout après l'accès.
- Le modèle servi reste en place tant que le critère n'est pas atteint.

## Calendrier

- Décision sur la piste : à l'appel avec le tuteur.
- Avis médical écrit, si C est retenue.
- Accès PhysioNet à BRSET : demande de Marc, préalable à toute preuve.
- J90 (30 janvier 2027) : une piste évaluée si l'accès à BRSET est obtenu à temps ; sinon, le plan
  figé et le développement sur les bases déjà lues, présentés comme tels.

## Ce que cette proposition ne montre pas

- Aucun gain : rien n'est calculé.
- Aucune comparaison directe aux systèmes autorisés, inaccessibles ici.
