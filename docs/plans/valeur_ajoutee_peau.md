# Plan : valeur ajoutée de la tête peau face à un modèle classique, sur DERM12345

**Statut : proposé le 23 décembre 2026, avant tout apprentissage du modèle classique.** Le commit
qui ajoute ce fichier sert d'empreinte. Pendant, pour la peau, du [plan rétine](valeur_ajoutee.md)
(résultat du 20 décembre : aucune supériorité, le modèle classique fait mieux).

## Pourquoi

Pour la peau, le projet a comparé PanDerm à DINOv2 et au seul profil du patient
([références simples](references_simples.md)), jamais à ce qu'une équipe technique ferait sans
modèle de fondation : réentraîner un réseau classique sur les images publiques. Sur la rétine, ce
réseau classique a fait nettement mieux que le modèle servi. Il faut savoir si c'est aussi le cas
pour la peau.

Question : **sur des dermoscopies d'un autre pays, la tête peau servie (PanDerm-Large figé, tête
linéaire) classe-t-elle mieux le mélanome qu'un réseau classique entièrement réentraîné sur les
mêmes images ?**

## Modèles comparés

Tous apprennent sur **exactement les images d'apprentissage de la tête servie** (ISIC 2019,
découpage `ImageList(..., "train")`), avec les mêmes 8 classes et les mêmes étiquettes.

| | Modèle | Apprentissage |
|---|---|---|
| **P** | tête peau servie : PanDerm-Large figé et tête linéaire, inchangés | déjà faite (20 nov.) |
| **KP1** | classique : ConvNeXt-Tiny préentraîné sur ImageNet, entièrement réentraîné | recette de K1, voir ci-dessous |
| **KP3** | généraliste : DINOv2-B figé et tête linéaire | déjà faite : ancienne tête du socle, `heads/isic2019_dinov2b_head.pt` (12 nov.), inchangée |

**Recette de KP1, celle de K1** ([`scripts/modele_classique.py`](../../scripts/modele_classique.py)) :
AdamW, taux 1e-4, weight decay 0,05, lots de 16, 10 époques, une époque de montée puis décroissance
en cosinus, graine 42, 224 pixels. Perte : entropie croisée binaire par classe, comme la tête servie.
Augmentations de K1 sans le masque du fond d'œil : retournement horizontal, rotation de ±15°,
luminosité, contraste et saturation. Transformation des images de la tête servie. Époque retenue : meilleure AUROC macro sur la validation ISIC 2019. **DERM12345 ne sert
à aucun choix.**

KP1 s'apprend sur Kaggle (carte graphique), dans un notebook commité avant le calcul, avec la liste
des images d'apprentissage et de validation exportée du dépôt. Les poids de KP1 sont figés par
empreinte avant toute lecture de DERM12345.

## Mesures

DERM12345 (Turquie, collection ISIC 399, CC BY), avec les mêmes images, les mêmes exclusions
(quasi-doublons d'ISIC 2019 : 0 le 19 novembre) et la même correspondance des diagnostics que la
[validation externe du 19 novembre](../DERMATOLOGIE.md#tête-panderm--isic-2020-sur-derm12345-19-novembre-2026).
IC à 95 % par bootstrap apparié sur les **patients** (`patient_id`, 1 000 tirages, graine 42).

### Critère principal

AUROC du mélanome. Écart P − KP1 et P − KP3 ; un écart est démontré si sa borne basse est > 0, ou
sa borne haute < 0 dans l'autre sens.

| Résultat | Ce qu'on pourra écrire |
|---|---|
| P bat KP1 et KP3 | « sur une base d'un autre pays, la tête peau classe mieux le mélanome que les deux alternatives testées » |
| P bat KP1, pas KP3 | l'avantage vient d'un grand modèle figé, pas de sa spécialisation sur la peau |
| P ne bat pas KP1 | aucune supériorité démontrée face à un modèle classique réentraîné |
| KP1 bat P | dit tel quel, comme pour la rétine |

### Utilité, sans verdict

- **Fausses alertes pour 100 lésions non mélaniques, à sensibilité 0,90 du mélanome**, pour les
  trois modèles. Seuil lu sur DERM12345, de la même façon pour chacun : c'est une comparaison,
  pas une performance attendue en service.
- AUROC macro des classes présentes dans DERM12345, pour les trois modèles.
- Test ISIC 2019 (même source que l'apprentissage) : mêmes mesures, pour situer l'écart entre
  la base d'origine et la base externe.

## Ce que ce plan ne montrera pas

- **Le résultat de P sur DERM12345 est déjà connu** (AUROC du mélanome 0,947, 19 novembre). D'où
  les règles ci-dessus, écrites avant, et des choix de KP1 faits sur ISIC 2019 seulement. KP3 est
  une tête existante, apprise le 12 novembre, jamais évaluée sur DERM12345.
- **Aucune comparaison à un produit autorisé** : aucun n'est accessible ici.
- Un seul réseau classique, une seule graine, une seule base externe, d'un seul pays. Les bénins
  de DERM12345 ne sont pas tous confirmés par histologie (les malins le sont).
- Le préentraînement de PanDerm comprend des sources non publiques : un recouvrement avec
  DERM12345 ne peut pas être exclu, ce qui favoriserait P.
- Un résultat favorable à P devra être confirmé sur une autre base de dermoscopie jamais lue.

## Exécution

1. Commit de ce plan.
2. Notebook Kaggle de KP1 et script d'export de la liste des images, commités ; apprentissage de
   KP1 sur Kaggle (lancé par Marc), puis poids figés par empreinte. Représentations DINOv2-B de
   DERM12345 calculées sur le PC (jamais calculées jusqu'ici : ni KP1 ni KP3 n'ont lu cette base).
3. Script `scripts/valeur_ajoutee_peau.py` et tests, commités **avant toute évaluation de KP1 ou
   KP3 sur DERM12345**.
4. Passage unique. Rapport `results/valeur_ajoutee_peau.json`, totaux seulement, publié quel que
   soit le résultat (README, `docs/RESULTATS.md`, note J90).

## Ajouts datés

**24 décembre 2026, avant toute lecture de DERM12345 et du test ISIC 2019** : tolérance du contrôle
« figer » de KP1. Le 23, le contrôle a refusé KP1 : écart maximal de 7,4e-3 entre les scores de
validation calculés sur Kaggle (GPU, demi-précision) et sur le PC (simple précision), pour une
tolérance de 1e-3 fixée sans mesure. L'écart est le bruit de la demi-précision : médiane 3,5e-6,
moyenne signée 1,4e-5, 99 % des écarts sous 1,65e-3 ; AUROC macro de validation identique au
5e chiffre (0,94389) ; la demi-précision simulée sur le PC donne jusqu'à 1,1e-2. Mêmes pixels, même
découpage (21 712 images), même modèle. **Nouveau contrôle** : écart maximal par score ≤ 1e-2, et
AUROC macro de validation du PC égale, à 1e-4 près, à celle enregistrée sur Kaggle pour l'époque
retenue. Ce contrôle ne lit que la validation ISIC 2019 ; mesures, critères et passage unique
inchangés.
