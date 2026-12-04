# Plan : de meilleures cartes pour `predict.py --explain`

**Statut : proposé et validé par le tuteur le 4 décembre 2026, avant tout calcul sur les bases
de test.** Suite de l'[occlusion externe](occlusion_externe.md) (4 décembre).

## Pourquoi

Les cartes d'occlusion de `--explain` suivent les lésions au-delà de leur position, mais
l'accord reste modeste : AUROC au pixel 0,657 sur IDRiD et 0,673 sur DDR. Le carré masqué
couvre 1/7 de l'image, trop gros pour les petites lésions. Question : une autre carte
suit-elle mieux les lésions, sur des images que ni son réglage ni le pré-entraînement de
Green n'ont vues ?

## Réglage (développement, fait le 4 décembre, 54 images d'apprentissage d'IDRiD seulement)

Aucune image de test n'a été lue. Union des lésions, même mesure que l'occlusion externe.

| Variante | AUROC au pixel | Écart à la position | Enrichissement 5 % |
|---|---|---|---|
| V0 : occlusion actuelle (carré 1/7) | 0,657 | +0,086 | ×3,0 |
| V1 : segmentation par case (tokens de Green, régression logistique, validation croisée en 5 plis par image) | **0,837** | **+0,250** | ×7,5 |
| V0 + V1 (moyenne normalisée) | 0,804 | +0,220 | ×5,8 |
| V2 : occlusion fine (carré 1/14, pas 1/28 ; 4 h de calcul pour 54 images) | 0,632 | +0,075 | ×3,6 |
| V3 : une segmentation par lésion, combinées (« au moins une ») | 0,837 | +0,251 | ×7,6 |

Un carré plus petit ne rapproche pas l'occlusion des lésions (V2, et 4 fois plus lent).
V3 n'apporte rien par rapport à V1 ; V1 est plus simple. Script du test :
`scripts/cartes_explain.py` (tests `tests/test_cartes_explain.py`).

## Variante retenue (à figer avant le test)

**V1.** Régression logistique par case sur les tokens de Green (grille
28×28, C = 1, standardisation), apprise sur les 54 images d'apprentissage d'IDRiD, cible =
union des lésions (MA, HE, EX, SE). Figée avant tout calcul de test.

**Ce que la carte montre change** : l'occlusion montre « ce qui fait monter le score de
rétinopathie » ; la segmentation montre « où sont probablement les lésions ». La planche et le
README devront le dire.

## Bases de test (passage unique)

1. **IDRiD, 27 images de test** (Inde) : aveugle pour Green (pas dans son pré-entraînement :
   AIROGS en partie, DDR, ODIR-2019, article RETFound-Green, section méthodes). Déjà utilisées
   pour la segmentation par lésion le 6 novembre, jamais pour la cible « union ».
2. **DDR, 757 images** (Chine) : non aveugle pour Green, comme le 4 décembre.
3. **TJDR, 113 images de test** (hôpital Tongji, Shanghai ; partage des auteurs) : aveugle
   pour Green, accès libre sans demande, licence Apache-2.0, mêmes quatre lésions qu'IDRiD
   annotées au pixel. Images en double avec DDR (vérification inter-bases avant mesure)
   retirées et leur nombre publié. Cartes d'occlusion de Green calculées comme sur DDR
   (code de `predict.py --explain`), sans lire les masques.

**Modification déclarée le 4 décembre, après validation et avant tout calcul** : la version
validée prévoyait pour la base aveugle e-ophtha ou FGADR « si l'accès est obtenu ». Les deux
exigent une demande d'accès dont le délai dépasse le calendrier ; TJDR, en accès libre, la
remplace. Méthode, variante et critère principal inchangés. Le résultat de TJDR est écrit
dans un fichier à part (`results/cartes_explain_tjdr.json`), calculé après celui des deux
premières bases.

## Critères (fixés avant calcul)

- **Principal** (IDRiD test et DDR, union des lésions) : la borne basse de l'IC de l'écart
  « variante retenue − occlusion actuelle » (AUROC au pixel, appariée par image) dépasse 0
  sur les deux bases.
- **Secondaire** : même écart sur TJDR (base aveugle d'un autre centre).
- Descriptifs : écart à la position, enrichissement 5 %, par type de lésion.
- IC à 95 % par bootstrap sur les images (1 000 tirages, graine 42).

## Conséquences prévues

- Critère atteint : `--explain` propose la nouvelle carte (option à décider : remplacement ou
  seconde planche), README et guide mis à jour, l'occlusion reste disponible.
- Non atteint : rien ne change dans `predict.py` ; le résultat est publié tel quel.

## Biais et limites déclarés

- La segmentation est apprise sur un seul centre (54 images, toutes malades).
- DDR n'est pas aveugle pour Green ; les 27 images de test d'IDRiD ont déjà servi le 6 novembre.
- Une carte de segmentation n'explique pas la décision du modèle.
