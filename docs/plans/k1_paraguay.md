# Plan : K1 et le dépistage servi sur une base du Paraguay, jamais lue

**Statut : plan du 24 décembre 2026, écrit et commité avant toute lecture de la base.** Deuxième
base jamais lue pour le [plan K1 comme dépistage](k1_depistage.md), et repère sur le critère des
produits autorisés ([à adresser](k1_a_adresser.md)), avec les mêmes seuils et les mêmes règles.

## Base

« Dataset from fundus images for the study of diabetic retinopathy »
([Zenodo 4891308](https://zenodo.org/records/4891308), Castillo Benítez et al., *Data in Brief* 36,
2021, CC BY 4.0) : 1 437 photos couleur, Hôpital de Clínicas, Universidad Nacional de Asunción
(Paraguay), caméra Zeiss Visucam 500, classées par des ophtalmologistes en 7 catégories. Jamais
utilisée dans le projet ; ni dans le pré-entraînement de RETFound-Green (AIROGS, DDR, ODIR), ni dans
les images d'apprentissage de V et K1 (RFMiD, EyePACS). Seule la fiche Zenodo a été lue (effectifs
par catégorie compris) ; l'archive est téléchargée, MD5 de Zenodo vérifié, rien n'est ouvert.

**Correspondance des 7 catégories, fixée maintenant** (échelle à 5 stades) : pas de signe = 0 ;
légère = 1 ; modérée = 2 ; sévère et très sévère = 3 ; proliférante et proliférante avancée = 4.
« Toute rétinopathie » = stade ≥ 1 ; « à adresser » = stade ≥ 2. La catégorie de chaque image est
lue dans le fichier d'annotations ou, à défaut, dans le nom de son dossier, selon la structure de
l'archive, contrôlée avant d'ouvrir les catégories.

## Mesures et critères

- **Unité** : par patient (moyenne par œil, puis maximum ; pour « à adresser », règle A du 18
  décembre) si un identifiant patient existe ; sinon par image. Choix fait sur la structure.
- **Doublons** : images identiques octet pour octet à une image d'une base déjà utilisée retirées,
  nombre publié.
- **Toute rétinopathie**, seuils A déjà fixés (V 0,124, K1 0,045) : critères du plan K1 (borne basse
  de la sensibilité de K1 ≥ 0,80 ; fausses alertes K1 − V, borne haute < 0).
- **À adresser**, seuils B déjà fixés (V 0,156, K1 0,129) : lecture du plan « à adresser » (bornes
  basses 0,87 en sensibilité et 0,85 en spécificité sur les stades 0 et 1).
- IC à 95 % par bootstrap apparié (1 000 tirages, graine 42). Statut : **externe indépendant**.

## Ce que ce plan ne montrera pas

- Un seul hôpital, une seule caméra ; gain valable pour cette base seulement.
- Catégories « sévère » et « très sévère » réunies, comme « proliférante » et « avancée ».
- Pas une comparaison directe aux produits autorisés (autres patients).

## Exécution

1. Commit de ce plan.
2. Structure contrôlée (fichiers, colonnes, effectifs, sans aucun score) ; script et tests commités.
3. Passage unique sur le PC, publié tel quel ; totaux seulement.

## Résultat (passage unique du 24 décembre 2026)

Lancé une seule fois, sur `50e462f` (dépôt propre). Fichier : `results/k1_paraguay.json`. 1 437
images, par image (pas d'identifiant patient) ; aucun doublon exact. 726 avec une rétinopathie, 720
à adresser.

**Toute rétinopathie, seuils A (V 0,124, K1 0,045)** :

| Modèle | Sensibilité [IC 95 %] | Spécificité | Fausses alertes pour 100 | Cas ratés pour 100 |
|---|---|---:|---:|---:|
| V | 0,908 [0,887 ; 0,928] | 0,648 | 17,4 | 4,7 |
| K1 | 0,977 [0,966 ; 0,986] | 0,561 | 21,7 | 1,2 |

- Condition d'usage atteinte (borne basse 0,966). **Fausses alertes non réduites** : K1 − V = +4,3
  [+2,2 ; +6,4] pour 100 images. Ligne du tableau : « pas de réduction démontrée en service » sur
  cette base. Ici, le seuil fixé de K1 déplace le compromis : il rate quatre fois moins de cas, au
  prix de plus d'alertes.

**À adresser** (sensibilité / spécificité sur les stades 0 et 1) : seuils A, V 0,910 / 0,646, K1
0,979 / 0,559 ; seuils B, V 0,879 / 0,741, K1 0,958 [0,944 ; 0,972] / 0,771 [0,741 ; 0,803]. Aucun
modèle n'est au niveau des repères publiés.

**Ce que ça change** : sur quatre bases, K1 à seuil fixé réduit les fausses alertes sur trois
(MMRDR, Jichi, SUSTech-SYSU) et en donne plus sur la quatrième (Paraguay), où il détecte nettement
mieux. Le seuil de K1 ne se transpose donc pas partout : comme pour V, il doit être vérifié sur
chaque site ([adapter à un site](../ADAPTATION_SITE.md)).
