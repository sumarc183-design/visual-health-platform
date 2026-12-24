# Plan : le modèle classique K1 comme dépistage, avec un seuil fixé d'avance

**Statut : plan du 24 décembre 2026, proposé, écrit et commité avant tout calcul.** Il mesure
seulement : servir K1 à la place de V demande l'accord de Marc et du tuteur, après le résultat.
Suite des demandes du tuteur du 23 décembre (réduire les fausses alertes, valeur ajoutée face aux
modèles classiques, validation indépendante).

## Pourquoi

Sur les deux bases indépendantes, le modèle classique K1 (ConvNeXt-Tiny réentraîné sur les mêmes
images que la tête servie) fait nettement moins de fausses alertes que le dépistage servi V et que
RETFound-Green adapté (G), à sensibilité 0,90 :

| Base | V | G | K1 |
|---|---:|---:|---:|
| Jichi, moitié « test », pour 100 examens ([résultat](valeur_ajoutee.md)) | 37,9 | | 22,2 |
| MMRDR, pour 100 images ([résultat](adaptation_green.md)) | 27,1 | 21,4 | 6,8 |

Mais dans ces deux mesures, le seuil de chaque modèle est **lu sur la base elle-même** : c'est une
comparaison, pas un dépistage en service. Un dépistage servi a un seuil fixé avant de voir le site.
**La question est donc : avec un seuil fixé d'avance sur la validation EyePACS, comme pour V, K1
garde-t-il une sensibilité suffisante et moins de fausses alertes que V, sur les deux bases ?**

## Ce qui est comparé

- **V** : dépistage servi (`heads/dr_screening_green_head.pt`), inchangé, à son seuil servi
  (sensibilité 0,90 sur la validation EyePACS, `results/decision_dr_screening.json`).
- **K1** : inchangé, les poids évalués sur Jichi et MMRDR (empreinte `3ba3997dfb046538`). **Seuil
  de K1** fixé par ce plan, avant toute mesure : sensibilité 0,90 sur la même validation EyePACS
  (998 images, scores `k1_eyepacs_validation.npz` de l'apprentissage), même méthode que pour V
  (`choose_threshold`, politique « sensitivity »).
- G n'est pas repris : il fait moins bien que K1 sur MMRDR.

## Mesures

Aux seuils fixés ci-dessus, sans aucun réglage sur les bases :

- **MMRDR**, par image (pas d'identifiant patient), les 11 118 photos couleur, « toute
  rétinopathie » = stade 1 à 4 ; IC à 95 % par bootstrap apparié sur les images.
- **Jichi, moitié « test »** (1 370 patients), par patient : score moyen par œil, puis maximum des
  deux yeux (comme le rapport du 20 décembre), seuil appliqué à ce score pour les deux modèles ; IC
  à 95 % par bootstrap apparié sur les patients.
- Pour chacun : sensibilité, spécificité, fausses alertes pour 100 (images ou examens), cas ratés
  pour 100. Bootstrap : 1 000 tirages, graine 42. Les scores de K1 sont ceux déjà calculés
  (Jichi le 20 décembre, MMRDR le 23), vérifiés par leurs clés et l'empreinte de K1.

**Critères, sur chacune des deux bases :**

- **Condition d'usage** : borne basse de la sensibilité de K1 ≥ 0,80, le critère du dépistage servi.
- **Fausses alertes** : fausses alertes pour 100 de K1 − V, **borne haute < 0**.

| Résultat | Ce qu'on pourra écrire | Conséquence |
|---|---|---|
| Les deux critères atteints sur les deux bases | « avec un seuil fixé d'avance, le modèle classique garde la sensibilité du dépistage servi et réduit les fausses alertes sur deux bases indépendantes » | Proposer K1 comme dépistage servi, après accord ; V reste le socle des autres usages |
| Fausses alertes réduites, condition d'usage ratée sur une base | « K1 réduit les fausses alertes, mais son seuil doit être adapté au site » | K1 seulement avec un seuil adapté au site |
| Fausses alertes non réduites sur une base | « pas de réduction démontrée en service » | V reste servi |

## Ce que ce plan ne montrera pas

- **Pas de preuve sur une base jamais lue** : Jichi et MMRDR ont déjà servi à mesurer K1 (AUROC et
  fausses alertes à seuil lu sur place). Ce qui est nouveau, c'est le seuil fixé d'avance ; le
  statut est « externe exposé ». Une base jamais lue reste nécessaire avant tout usage clinique.
- Aucune comparaison directe aux systèmes autorisés.
- K1 est un réseau propre au dépistage de la rétinopathie : la carte de lésions, la qualité d'image
  et les autres indications restent sur RETFound-Green. Servir K1 ferait deux réseaux à maintenir.
- Une seule recette et une graine pour K1.

## Exécution

1. Commit de ce plan.
2. Script et tests, commités avant le calcul.
3. Passage unique sur le PC, publié tel quel ; aucun réglage après lecture.

## Résultat (passage unique du 24 décembre 2026)

Lancé une seule fois, sur `fe63410` (dépôt propre). Fichier : `results/k1_depistage.json`. Seuils
fixés sur la validation EyePACS : V 0,124 (seuil servi), K1 0,045.

| Base | Modèle | Sensibilité [IC 95 %] | Spécificité | Fausses alertes pour 100 | Cas ratés pour 100 |
|---|---|---|---:|---:|---:|
| MMRDR, 11 118 images | V | 0,910 [0,902 ; 0,918] | 0,512 | 28,9 | 3,7 |
| | **K1** | **0,962** [0,957 ; 0,968] | 0,632 | **21,8** | 1,5 |
| Jichi « test », 1 370 patients | V | 0,827 [0,793 ; 0,859] | 0,550 | 28,6 | 6,3 |
| | **K1** | **0,906** [0,879 ; 0,931] | 0,634 | **23,3** | 3,4 |

- **Condition d'usage atteinte sur les deux bases** : borne basse de la sensibilité de K1 à 0,957
  (MMRDR) et 0,879 (Jichi), au-dessus de 0,80.
- **Fausses alertes réduites sur les deux bases** : K1 − V = −7,1 [−7,9 ; −6,3] pour 100 images sur
  MMRDR, −5,3 [−7,8 ; −2,7] pour 100 examens sur Jichi.
- K1 rate aussi moins de cas que V : il est meilleur des deux côtés, pas seulement déplacé sur la
  courbe.
- **Ligne du tableau fixé d'avance** : « avec un seuil fixé d'avance, le modèle classique garde la
  sensibilité du dépistage servi et réduit les fausses alertes sur deux bases indépendantes ».
  **Conséquence : proposer K1 comme dépistage servi, après accord** ; V reste le socle des autres
  usages (carte de lésions, qualité, autres indications).
- **Ce que ça ne dit pas** : statut externe exposé (bases déjà lues pour K1) ; une base jamais lue
  reste nécessaire avant tout usage clinique.

## Ajouts datés

**24 décembre 2026, après le résultat ci-dessus, avant toute lecture de SUSTech-SYSU** : la
limite « bases déjà lues » est levée par une base jamais lue. **SUSTech-SYSU**
([figshare 12570770](https://figshare.com/articles/dataset/12570770), Li Lin et al., 2020 :
1 219 photos du fond d'œil de patients diabétiques et de témoins, Chine) n'a jamais servi dans le
projet ; elle n'est ni dans le pré-entraînement de RETFound-Green (AIROGS, DDR, ODIR), ni dans les
images d'apprentissage de V et de K1 (RFMiD, EyePACS). Archive téléchargée et MD5 de figshare
vérifié ; seule la fiche figshare a été lue. Ce qui est fixé maintenant :

- **Modèles et seuils** : V et K1 inchangés, aux seuils déjà fixés sur EyePACS (V 0,124, K1 0,045).
- **Images** : toutes les photos qui ont un stade de rétinopathie.
- **Étiquette** : la base donne trois protocoles de gradation. On prend l'échelle internationale à
  5 stades (ICDR) si elle en fait partie, sinon le premier protocole du fichier d'annotations ;
  « toute rétinopathie » = tout stade au-dessus de « pas de rétinopathie ». Le choix est fait sur
  les noms de colonnes et le README, avant d'ouvrir les stades.
- **Unité** : par patient (moyenne par œil, puis maximum des deux yeux) si un identifiant patient
  existe ; sinon par image. Choix fait sur la structure, avant d'ouvrir les stades.
- **Doublons** : images identiques octet pour octet à une image d'une base déjà utilisée retirées,
  nombre publié.
- **Critères et conséquences** : ceux de ce plan, sur SUSTech-SYSU seule. Statut : **externe
  indépendant** (base jamais lue). La base est petite : les intervalles seront plus larges, et un
  critère non atteint sera publié tel quel.
- **Ordre** : commit de cet ajout ; lecture du README et contrôle de la structure (colonnes,
  effectifs par stade, sans aucun score) ; script et tests commités ; passage unique, publié tel
  quel. Calcul sur ce PC ; totaux seulement.

**Résultat sur SUSTech-SYSU (passage unique du 24 décembre 2026, sur `25fe7ee`, dépôt propre ;
`results/k1_sustech.json`)** : 1 219 images, dont 588 avec une rétinopathie ; aucun doublon exact
des bases déjà utilisées. Aux seuils fixés sur EyePACS :

| Modèle | Sensibilité [IC 95 %] | Spécificité | Fausses alertes pour 100 images | Cas ratés pour 100 |
|---|---|---:|---:|---:|
| V | 0,978 [0,965 ; 0,989] | 0,777 | 11,6 | 1,1 |
| **K1** | **0,993** [0,986 ; 0,998] | 0,827 | **8,9** | 0,3 |

- Condition d'usage atteinte (borne basse 0,986) ; fausses alertes réduites : K1 − V = −2,6
  [−4,8 ; −0,7] pour 100 images. Les deux critères sont atteints sur cette base jamais lue.
- Le texte du verdict enregistré dit « sur deux bases indépendantes », repris du tableau principal
  du plan : ici, il faut lire « sur SUSTech-SYSU ».
- Base plus facile que MMRDR et Jichi pour les deux modèles (moins de fausses alertes) ; l'écart
  est plus petit, mais dans le même sens.
- **Bilan sur trois bases** (deux exposées, une jamais lue) : à seuil fixé d'avance, K1 détecte au
  moins autant et donne moins de fausses alertes que V partout. Proposer K1 comme dépistage servi
  reste soumis à accord.
