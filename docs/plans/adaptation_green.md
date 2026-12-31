# Plan : adaptation directe de RETFound-Green, pour réduire les fausses alertes

**Statut : plan du 23 décembre 2026, écrit et commité avant tout calcul.** Suite décidée après
l'arrêt de la [piste B](tete_riche.md) : orientation du tuteur du 23 décembre (adapter directement
RETFound-Green, réduire les fausses alertes, montrer une valeur ajoutée face aux modèles classiques,
preuve sur BRSET préservée de tout réglage).

## Pourquoi

Sur Jichi, à sensibilité 0,90, le dépistage servi (V : tête linéaire sur RETFound-Green **figé**)
donne 37,9 fausses alertes pour 100 examens, contre 22,2 pour un modèle classique entièrement
réentraîné sur **les mêmes images** (K1, ConvNeXt-Tiny ; [résultat](valeur_ajoutee.md)). Une tête plus
riche sur les représentations figées ne change rien (+0,002 d'AUROC). Il reste à savoir si c'est
le modèle de fondation figé qui limite : **RETFound-Green, entièrement adapté au dépistage avec la
recette de K1, fait-il au moins aussi bien que K1, et mieux que V ?**

Si oui, le projet garde son modèle de fondation et gagne en précision. Sinon, l'avantage d'un
modèle de fondation pour ce dépistage n'est pas démontré, et on l'écrit.

## Ce qui est comparé

- **V** : dépistage servi (`heads/dr_screening_green_head.pt`), inchangé.
- **K1** : modèle classique du [plan valeur ajoutée](valeur_ajoutee.md), inchangé : les poids évalués
  sur Jichi (empreinte `3ba3997dfb046538`, `embeddings/k1_k3/k1_convnext_tiny.pt`).
- **G** : RETFound-Green (ViT-S/14, 392 px) dont **tous les poids** sont appris, avec une sortie
  « toute rétinopathie » **initialisée par la tête de V** : avant apprentissage, G donne exactement
  les scores de V.

**Mêmes images que V et K1** : RFMiD « train » et la partie « apprentissage » d'EyePACS (coupe par
patient vérifiée par empreinte, comme pour K1), `crop-mask`, 392 px. **Recette de K1** : AdamW,
weight decay 0,05, lots de 16, une époque de montée puis décroissance cosinus, augmentations de K1,
10 époques, graine 42 ; normalisation propre à Green (0,5).

**Réglages choisis sur la seule validation EyePACS** (998 images, celle du seuil de V et du choix
d'époque de K1) : taux d'apprentissage 1e-5, 3e-5 ou 1e-4 (un modèle de fondation s'adapte en
général avec un taux plus bas qu'un réseau classique). Couple (taux, époque) retenu : meilleure
AUROC de validation. **Seuil de G** : comme pour V, sensibilité 0,90 sur cette validation.
Apprentissage sur Kaggle (environ 2 h pour les trois taux). G est figé par l'empreinte de ses poids
et son seuil avant toute lecture d'une base externe.

## Étape 1 : développement, sur les bases déjà lues (exploratoire)

Messidor-2, DeepDRiD, IDRiD, FDR26 et la moitié « test » de Jichi ont déjà été lues : leurs
chiffres orientent la suite, **ils ne prouvent rien**. Par image, comme à l'étape 1 de la piste B :
AUROC de V, K1 et G, et fausses alertes pour 100 images à sensibilité 0,90 (seuil lu sur chaque
base, même méthode pour tous).

**Règle pour passer à l'étape 2, fixée maintenant** : gain moyen d'AUROC de G sur V d'au moins
**+0,02** sur les cinq bases. Sinon, G s'arrête là, le résultat négatif est publié, et V reste servi.
L'écart moyen G − K1 est publié dans tous les cas, sans règle.

## Étape 2 : preuve, sur BRSET seulement

BRSET n'a jamais été lue. G, V et K1, figés, y sont évalués une seule fois, sur les mêmes patients
([plan BRSET](brset.md), ajout daté du 23 décembre). Par patient (moyenne par œil, puis maximum des
deux yeux), « toute rétinopathie », moitié « test » du plan BRSET ; IC à 95 % par bootstrap apparié
sur les patients (1 000 tirages, graine 42).

- **Critère 1, fausses alertes** : spécificité à sensibilité 0,90 (seuil lu sur BRSET pour chacun,
  même méthode), **G − V ≥ +0,10, borne basse > 0**.
- **Critère 2, face au modèle classique** : AUROC **G − K1, borne basse > 0**.
- **Condition d'usage** : au seuil de G choisi sur EyePACS, borne basse de la sensibilité ≥ 0,80,
  le critère du dépistage servi.

| Résultat | Ce qu'on pourra écrire | Conséquence |
|---|---|---|
| Critères 1 et 2 atteints | « sur une base jamais lue, l'adaptation du modèle de fondation réduit les fausses alertes et classe mieux qu'un modèle classique appris sur les mêmes images » | G remplace V après accord, avec la condition d'usage |
| Critère 1 seul | « l'adaptation réduit les fausses alertes ; pas de supériorité démontrée face au modèle classique » | G peut remplacer V après accord ; pas d'avantage sur K1 |
| Critère 1 non atteint | « pas de réduction démontrée des fausses alertes » | V reste servi |

La condition d'usage décide seulement si le seuil de G peut être servi tel quel ; sinon, il doit être
adapté au site.

## Ce que ce plan ne montrera pas

- Aucune comparaison directe aux systèmes autorisés.
- Un gain sur BRSET ne vaudra que pour BRSET (Brésil).
- Une seule recette, une graine ; trois taux seulement, choisis sur EyePACS.
- G apprend sur les images de V : la contrainte de licence d'EyePACS reste entière
  ([droits](../DROITS_DONNEES.md)), et G ne serait plus le socle figé commun aux trois indications
  (chaque indication aurait son propre réseau adapté).

## Exécution

1. Commit de ce plan, avec l'ajout daté au plan BRSET.
2. Script d'apprentissage, tests et notebook Kaggle, commités ; apprentissage sur Kaggle (lancé
   par Marc) ; G figé par empreinte.
3. Script de l'étape 1 et tests, commités avant le calcul ; étape 1 sur le PC, publiée telle quelle.
4. Étape 2 seulement si la règle est remplie et l'accès à BRSET obtenu.

## Ajouts datés

**23 décembre 2026, après-midi, avant toute lecture de MMRDR** : on a décidé de ne pas demander
l'accès à BRSET (coût). **L'étape 2 se fait sur MMRDR à la place de BRSET**
([figshare 29423747](https://figshare.com/articles/dataset/MMRDR/29423747), publiée le
1er juillet 2025, téléchargement libre, empreintes MD5 de figshare vérifiées). MMRDR n'a jamais servi
dans le projet et ne fait pas partie du pré-entraînement de RETFound-Green (AIROGS, DDR, ODIR).
Seules la fiche figshare et la liste de ses fichiers ont été lues : ni le README, ni les images, ni
les étiquettes. Ce qui est fixé maintenant :

- **Images** : les photos couleur du fond d'œil (CFP) seulement, toutes celles qui ont un stade ;
  ni grand champ, ni OCT. Pas de moitié « test » : aucune image de MMRDR ne sert à régler quoi que ce
  soit, et le seuil de chaque modèle est lu sur la base, même méthode pour tous.
- **Étiquette** : « toute rétinopathie » = tout stade au-dessus de « pas de rétinopathie » sur
  l'échelle à 5 stades de la base. La correspondance des stades est lue dans le README seul.
- **Unité** : par patient (moyenne par œil, puis maximum des deux yeux) si le README ou les noms de
  fichiers donnent un identifiant patient ; sinon par image, ce qui sera écrit. Ce choix se fait sur
  la structure, avant d'ouvrir les stades. IC à 95 % par bootstrap apparié sur la même unité
  (1 000 tirages, graine 42).
- **Doublons** : les images identiques octet pour octet à une image d'une base déjà utilisée sont
  retirées avant le calcul ; leur nombre est publié.
- **Critères et conséquences** : inchangés (critère 1, critère 2, condition d'usage, tableau
  ci-dessus), « BRSET » se lisant « MMRDR ». Un gain sur MMRDR ne vaudra que pour MMRDR.
- **Protection** : calcul sur le PC du projet seulement ; les scripts n'affichent et n'écrivent que
  des totaux ; images, scores et étiquettes restent hors du dépôt.
- **Ordre** : commit de cet ajout, puis lecture du README et contrôle de la structure (colonnes,
  effectifs par stade), puis script de l'étape 2 et tests commités avant le calcul, puis passage
  unique si la règle de l'étape 1 est remplie. Le rapport n'est jamais réécrit.

## Résultats des étapes 1 et 2 (23 et 24 décembre 2026, passage unique)

Section ajoutée le 31 décembre 2026 : les chiffres étaient publiés dans les fichiers de résultats et
dans [RESULTATS](../RESULTATS.md), pas encore ici. Ils sont recopiés tels quels, sans nouveau calcul.
G : empreinte `aaf81eae62d31047` ; K1 : `3ba3997dfb046538` ; calcul au commit `5627069`.

**Étape 1, bases déjà lues (exploratoire)** ([`results/green_etape1.json`](../../results/green_etape1.json)).
AUROC par image ; fausses alertes pour 100 images à sensibilité 0,90.

| Base | Images | AUROC V / K1 / G | Fausses alertes V / K1 / G |
|---|---:|---|---|
| Messidor-2 | 1 744 | 0,752 / 0,880 / 0,844 | 43,5 / 25,1 / 33,7 |
| DeepDRiD | 2 000 | 0,889 / 0,901 / 0,901 | 16,2 / 12,2 / 14,4 |
| IDRiD | 516 | 0,934 / 0,975 / 0,962 | 6,4 / 0,8 / 1,6 |
| FDR26 | 2 999 | 0,785 / 0,819 / 0,792 | 11,2 / 12,0 / 12,1 |
| Jichi, moitié « test » | 2 697 | 0,802 / 0,887 / 0,838 | 43,3 / 31,1 / 43,6 |

Gain moyen d'AUROC G − V : **+0,035**, règle de +0,02 remplie, passage à l'étape 2. Écart moyen
G − K1 : −0,025.

**Étape 2, MMRDR, base jamais lue** ([`results/green_etape2_mmrdr.json`](../../results/green_etape2_mmrdr.json)).
11 118 photos couleur, dont 4 539 avec une rétinopathie ; unité : image (pas d'identifiant patient) ;
aucun doublon exact retiré. IC à 95 % par bootstrap apparié.

| Mesure | V | K1 | G | Écart |
|---|---|---|---|---|
| AUROC | 0,866 | 0,954 | 0,906 | G − K1 : −0,048 [−0,053 ; −0,042] |
| Spécificité à sensibilité 0,90 | 0,543 | 0,886 | 0,638 | G − V : +0,095 [+0,054 ; +0,135] |
| Fausses alertes pour 100 images, à sensibilité 0,90 | 27,1 | 6,8 | 21,4 | |

- Critère 1 (G − V ≥ +0,10, borne basse > 0) : **non atteint** (+0,095).
- Critère 2 (G − K1, borne basse > 0) : **non atteint**.
- Condition d'usage : atteinte (sensibilité de G au seuil EyePACS 0,925 [0,917 ; 0,932]).

Verdict du plan : « pas de réduction démontrée des fausses alertes » ; G n'est pas servi. Le choix
de K1 pour le dépistage a été fait ensuite, le 29 décembre
([décisions](../REPONSE_DEMANDES_23_DEC.md)).
