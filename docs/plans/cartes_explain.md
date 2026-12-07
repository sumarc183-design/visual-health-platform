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

## Résultat du critère principal (passage unique du 4 décembre 2026)

`scripts/cartes_explain.py`, résultat `results/cartes_explain.json`. AUROC au pixel, union des
lésions, moyenne par image [IC à 95 %].

| Base | Segmentation par case | Occlusion actuelle | Écart apparié | Écart à la position (segmentation) |
|---|---|---|---|---|
| IDRiD test (27 images, aveugle pour Green) | 0,859 [0,843 ; 0,876] | 0,657 [0,621 ; 0,694] | **+0,203 [+0,171 ; +0,236]** | +0,272 |
| DDR (757 images, non aveugle) | 0,855 [0,847 ; 0,862] | 0,673 [0,662 ; 0,684] | **+0,182 [+0,171 ; +0,192]** | +0,308 |

**Critère principal atteint** : la borne basse de l'écart dépasse 0 sur les deux bases. Par
lésion, la segmentation fait mieux partout ; l'écart le plus faible porte sur les
microanévrismes (IDRiD test +0,082 [+0,053 ; +0,112], DDR +0,132), le plus fort sur les
exsudats cotonneux, que l'occlusion ne suit pas sur IDRiD test (AUROC 0,421).
Enrichissement des 5 % de pixels les plus chauds : ×7,0 contre ×2,9 (IDRiD test), ×10,7
contre ×4,3 (DDR).

Limites : la carte de segmentation montre où sont probablement les lésions, pas ce qui fait
monter le score ; DDR n'est pas aveugle pour Green.

## Résultat du critère secondaire (TJDR, passage unique du 4 décembre 2026)

`scripts/cartes_explain_tjdr.py`, résultat `results/cartes_explain_tjdr.json`. 113 images de
test, aucune presque identique à une image de DDR ou d'IDRiD ; 9 sans lésion (AUROC non
définie), 104 analysées.

| Union des lésions | Segmentation par case | Occlusion actuelle | Écart apparié |
|---|---|---|---|
| TJDR (104 images, aveugle, autre centre) | 0,835 [0,798 ; 0,867] | 0,741 [0,712 ; 0,772] | **+0,093 [+0,044 ; +0,138]** |

**Critère secondaire atteint.** Écart à la position : +0,227 pour la segmentation, +0,085
pour l'occlusion. Enrichissement 5 % : ×11,6 contre ×4,2. Par lésion, écart positif partout,
IC au-dessus de 0 pour HE (+0,080), EX (+0,093) et SE (+0,138) ; microanévrismes +0,062
[−0,019 ; +0,137], non tranché (37 images seulement en ont). L'écart est plus petit que sur
IDRiD test et DDR : sur TJDR, l'occlusion fait mieux qu'ailleurs (0,741).

**Suite décidée le 4 décembre** : la segmentation devient une **seconde planche** de
`--explain` (l'occlusion reste la première), car les deux cartes ne disent pas la même chose.
Modèle servi : `heads/lesions_green_cells.pt`, construit par `scripts/build_lesion_model.py`,
identique case par case à la variante mesurée ; tokens du modèle servi identiques à ceux de
la mesure (écart maximal 7×10⁻⁵ sur IDRiD_01). Affichage : les 5 % de pixels à la plus
forte probabilité, règle de l'enrichissement mesuré.
