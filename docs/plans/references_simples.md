# Plan : références simples (rétine et peau)

**Statut : proposé et validé par le tuteur le 25 novembre 2026 (Point du 25-11), avant tout calcul.**
Aucune des références décrites ici n'a encore été apprise ni mesurée. Le commit qui ajoute
ce fichier sert d'empreinte.

## Pourquoi

Les résultats du projet comparent surtout des modèles spécialisés entre eux (RETFound contre
Green, DINOv2 contre PanDerm). Deux questions plus simples restent sans réponse chiffrée :

1. **Rétine** : un modèle généraliste, appris sur des photos ordinaires, ferait-il presque
   aussi bien qu'un modèle spécialisé en fond d'œil ? Sans cette référence, l'apport de
   Green et de RETFound n'est pas mesuré.
2. **Peau** : le modèle fait-il mieux que le seul profil du patient (âge, sexe, site de la
   lésion) ? Ces trois informations prédisent déjà une partie des diagnostics (par exemple,
   les kératoses chez les personnes âgées).

## 1. Rétine : modèle généraliste

**Comparaison** : DINOv2-B (ViT-B/14, appris sur des images naturelles, déjà utilisé pour le
routeur et le détecteur qualité) contre Green, avec la **même tête linéaire et les mêmes
réglages** que la baseline (graine 42), sur les mêmes découpages.

| Base | Découpage | Mesure |
|---|---|---|
| RFMiD (principale) | Officiel : 1 920 / 640 / 640 | AUROC macro au test, 28 classes (27 présentes au test) |
| ODIR-5K, étiquettes par œil (confirmation) | Par patient, 70/15/15 | AUROC macro au test, 8 classes |

**Embeddings à calculer** : DINOv2-B sur RFMiD (3 200 images) et ODIR (6 392 images), avec la
préparation `crop-mask` à 224 px utilisée pour les autres modèles. C'est faisable sur CPU en
local (environ 30 minutes). Le cache sera enregistré avec ses empreintes, comme les autres.

**Critère (fixé)** : sur le test RFMiD, écart Green − DINOv2-B en AUROC macro, avec un IC à
95 % par bootstrap apparié sur les images (1 000 tirages, graine 42), comme pour les
comparaisons de la baseline. L'apport du modèle spécialisé est **démontré** si la borne basse
de l'IC est > 0. ODIR est rapportée avec les mêmes mesures, sans critère.

**Conséquence prévue** : dans tous les cas, l'écart est écrit dans le README et la note J90.
Si l'apport n'est pas démontré, on le dit clairement : le choix d'un modèle spécialisé
reposerait alors sur d'autres arguments (confirmations externes, dépistage), pas sur ce test.

## 2. Peau : profil du patient seul

**Comparaison** : un modèle « profil seul », sans image, contre la tête peau servie
(PanDerm, ISIC 2019).

- **Variables** : âge approximatif, sexe, site anatomique (métadonnées officielles ISIC 2019),
  avec un indicateur pour chaque valeur manquante.
- **Modèle** : régression logistique multinomiale (8 classes), réglages par défaut de
  scikit-learn, sans recherche d'hyperparamètres.
- **Apprentissage et test** : mêmes découpages que la tête servie (entraînement ISIC 2019 ;
  test officiel de 6 191 images, sans « UNK »).

**Critère (fixé)** : sur le test ISIC 2019, écart tête servie − profil seul en AUROC macro,
avec un IC à 95 % par bootstrap apparié sur les images (le test officiel n'a pas
d'identifiant de lésion). Le modèle fait mieux que le profil si la borne basse de l'IC est
> 0.

**Rapporté aussi, sans critère** :

- l'AUROC du profil seul par classe, pour savoir quels diagnostics le profil prédit déjà
  bien ;
- les mêmes mesures sur DERM12345, si ses métadonnées contiennent ces variables (à vérifier
  à la lecture des fichiers, avant le calcul).

**Hors de ce plan** : combiner l'image et le profil. Ce serait un nouveau modèle à servir, avec
son propre plan.

## Réserves

- Les tests RFMiD et ISIC 2019 ont déjà été lus pour les modèles actuels. Ces références y
  sont mesurées une seule fois, avec des réglages fixés ici, sans retouche après lecture.
- Le bootstrap par image est un peu optimiste quand une même lésion ou un même patient a
  plusieurs images (déjà signalé pour ces bases).
- Le profil ISIC est incomplet : les valeurs manquantes sont gardées et signalées, sans
  imputation savante.

## Exécution prévue (après le plan par patient, avant J60)

Deux scripts sur CPU, `scripts/baseline_generalist_retina.py` et `scripts/baseline_skin_profile.py`.
Ils écriront `results/baseline_generalist_retina.json` et `results/baseline_skin_profile.json`
(totaux seulement), avec un test sur données synthétiques pour chacun.

## Résultat (passage unique du 25 novembre 2026)

Calculé une seule fois avec les réglages ci-dessus, sans retouche après lecture.
Fichiers : `results/baseline_generalist_retina.json` et `results/baseline_skin_profile.json`.

### Rétine : critère non atteint

| Test, AUROC macro | Green | DINOv2-B | RETFound |
|---|---|---|---|
| RFMiD (640 images, 27 classes) | 0,871 | 0,863 | 0,846 |
| ODIR-5K, par œil | – | 0,846 | 0,848 |

- **Green − DINOv2-B sur RFMiD : +0,008 [−0,015 ; +0,035]**. La borne basse est sous 0 :
  l'apport du modèle spécialisé **n'est pas démontré** sur ce test. Un modèle généraliste
  d'images naturelles, avec la même tête, fait à peu près aussi bien.
- RETFound − DINOv2-B (sans critère) : RFMiD −0,017 [−0,052 ; +0,018] ; ODIR +0,002
  [−0,034 ; +0,035].
- **Écart au plan** : ODIR devait comparer Green à DINOv2-B. Il n'existe pas d'embedding Green
  d'ODIR, et ODIR fait partie du pré-entraînement de Green. La confirmation ODIR compare donc
  RETFound (le modèle de la baseline ODIR) à DINOv2-B.
- L'empreinte du checkpoint RETFound ne peut pas être vérifiée sur ce poste (avertissement
  habituel).

**Conséquence, comme prévu** : le README et la note J90 disent que l'apport du modèle
spécialisé n'est pas démontré par ce test. Le choix de Green repose sur d'autres arguments
(confirmations externes de la rétinopathie, dépistage, coût sur CPU), pas sur ce test.

### Peau : critère atteint

- Tête servie (PanDerm) **0,918** contre profil seul **0,692** sur le test ISIC 2019
  (6 191 images) : écart **+0,226 [+0,209 ; +0,240]**. L'image apporte nettement plus que
  l'âge, le sexe et le site.
- AUROC du profil seul par classe : MEL 0,624, NV 0,802, BCC 0,661, AK 0,886, BKL 0,673,
  DF 0,596, VASC 0,546, SCC 0,749. **Kératose actinique** : le profil seul (sujet âgé, tête
  et cou) fait presque aussi bien que l'image (écart d'environ +0,01).
- DERM12345 : non mesuré, son `metadata.csv` ne contient ni âge, ni sexe, ni site.
