# Plan : démontrer la valeur ajoutée de la tête peau sur des dermoscopies jamais lues

**Statut : proposé le 24 décembre 2026, avant tout téléchargement des images et toute lecture de
scores.** Le commit qui ajoute ce fichier sert d'empreinte. Suite du
[plan DERM12345](valeur_ajoutee_peau.md).

## Pourquoi

Sur DERM12345, la tête peau servie (P, PanDerm-Large figé) n'a pas battu de façon démontrée le
modèle classique réentraîné (KP1, ConvNeXt-Tiny) : AUROC du mélanome P − KP1 = +0,017
[−0,007 ; +0,043], avec 400 mélanomes. Elle donnait aussi moins de fausses alertes à sensibilité
0,90 (13,8 contre 22,3 pour 100 lésions non mélaniques), mais sans verdict prévu.

Reprendre DERM12345 ou y ajouter des images après avoir vu le résultat fausserait la preuve. Ce plan
teste donc, sur **une nouvelle base jamais lue et assez grande**, l'hypothèse née de DERM12345 :
**à sensibilité égale, P donne moins de fausses alertes que KP1**.

## Base

Images publiques de l'archive ISIC (API v2), **dermoscopies des collections 294** (« Melanoma and
Nevus Dermoscopy Images with Confirmed Histopathological Diagnosis »), **469** (ISIC-DICM-17K) et
**482** (IMA++), réunies sans doublon d'identifiant. Utilisées pour l'évaluation seulement, sans
redistribution.

Exclusions, dans cet ordre, sur les seules métadonnées :

1. identifiant d'image (`isic_id`) présent dans une base déjà utilisée sur ce PC : ISIC 2019
   (apprentissage et test), ISIC 2020, DERM12345, MILK10k, SLICE-3D, PAD-UFES-20 ;
2. lésion (`lesion_id`) ou patient (`patient_id`) déjà présents dans l'une de ces bases ;
3. image non dermoscopique, diagnostic absent, ou diagnostic de niveau 1 « Indeterminate ».

Repérage du 24 décembre, sur les métadonnées seulement (aucune image, aucun score) : après les
exclusions 1 et 2, il reste **18 412 images, dont 1 926 mélanomes** ; 5 850 images ont un
`patient_id`.

Après le téléchargement, et avant tout score : quasi-doublons d'une image d'apprentissage d'ISIC 2019
ou d'ISIC 2020 retirés, par la règle du 19 novembre (cosinus PanDerm ≥ 0,999).

Étiquettes : correspondance `DERM_TO_ISIC` de la validation du 19 novembre. Mélanome = « Melanoma,
NOS », « Melanoma in situ », « Melanoma Invasive ». Tout autre diagnostic compte comme non-mélanome.

## Modèles

Inchangés, figés avant ce plan :

- **P** : tête peau servie, `heads/isic2019_panderm_head.pt`, sur PanDerm-Large figé ;
- **KP1** : ConvNeXt-Tiny réentraîné sur ISIC 2019, empreinte `92c2bdd11f666c70`
  (`results/valeur_ajoutee_peau_kp1.json`).

KP3 (DINOv2-B) n'est pas repris : la question est le modèle de fondation contre le modèle classique.

## Mesures

IC à 95 % par bootstrap apparié (1 000 tirages, graine 42) sur des grappes : le patient s'il est
connu, sinon la lésion, sinon l'image.

### Critères, dans un ordre fixé

1. **Fausses alertes pour 100 lésions non mélaniques, à sensibilité 0,90 du mélanome.** Le seuil est
   lu sur la base, pour chaque modèle et dans chaque tirage. C'est une comparaison de deux courbes
   ROC au même point, pas une performance attendue en service. Écart P − KP1 ; **démontré si sa
   borne haute est < 0**.
2. **AUROC du mélanome**, écart P − KP1, **démontré si sa borne basse est > 0**. Ce critère ne peut
   conclure que si le critère 1 est démontré (procédure séquentielle : le risque d'erreur global
   reste 5 %).

| Résultat | Ce qu'on pourra écrire |
|---|---|
| 1 et 2 démontrés | « sur des dermoscopies jamais lues, la tête peau classe mieux le mélanome qu'un modèle classique réentraîné, et donne moins de fausses alertes à sensibilité égale » |
| 1 seul démontré | « à sensibilité égale, la tête peau donne moins de fausses alertes qu'un modèle classique réentraîné » |
| 1 non démontré | aucune valeur ajoutée démontrée face au modèle classique |
| écart du critère 1 de borne basse > 0 | KP1 donne moins de fausses alertes que P : dit tel quel |

### Sans verdict

- Sensibilité réelle au seuil lu, pour chaque modèle.
- AUROC macro des classes présentes.
- Les deux critères, collection par collection (294, 469, 482).

## Ce que ce plan ne montrera pas

- L'hypothèse vient de DERM12345 : elle est confirmée ou non ici, sur d'autres images, et non
  choisie ici.
- Les trois collections sont pour l'essentiel des centres déjà présents dans l'archive ISIC (même
  vocabulaire, des sources semblables à celles d'ISIC 2019). C'est une base jamais lue, pas un
  autre pays au sens de DERM12345.
- Le préentraînement de PanDerm (2,1 millions d'images sans étiquettes, 11 sources) n'est pas
  publié image par image : on ne peut pas exclure qu'il ait vu certaines de ces images, sans leurs
  diagnostics. Cela favoriserait P.
- 12 562 images n'ont pas de patient connu : les grappes sont alors la lésion ou l'image, ce qui
  peut rétrécir un peu les intervalles.
- Aucune comparaison à un produit autorisé ; un seul modèle classique, une seule graine.

## Exécution

1. Commit de ce plan.
2. Script `scripts/valeur_ajoutee_peau_isic_inedit.py` et tests, commités :
   - `preparer` : métadonnées par l'API, exclusions, téléchargement des images (hors dépôt,
     `data/raw/isic_inedit/`) ;
   - `representations` : représentations PanDerm des images, **sans lire aucune étiquette ni aucun
     score**, puis quasi-doublons ;
   - `rapport` : passage unique, refusé si le rapport existe déjà ou si KP1 n'est pas celui figé.
3. Les étapes `preparer` et `representations` peuvent tourner avant le commit du script de
   rapport : elles ne lisent aucune étiquette.
4. Passage unique. Rapport `results/valeur_ajoutee_peau_isic_inedit.json`, totaux seulement, publié
   quel que soit le résultat.

## Ajouts datés

**24 décembre 2026, 14 h, avant toute lecture des étiquettes et des scores** (audit du 24, P1-2) :
le rapport ne peut plus s'arrêter après la lecture des étiquettes. Une collection sans mélanome, ou
sans tirage à deux classes, est notée « non calculable » ; une valeur non finie est écrite vide. Les
scores de P et de KP1 sont enregistrés hors dépôt avant toute mesure : si le calcul s'arrêtait
malgré tout, la reprise relirait ces scores sans les recalculer, et l'arrêt serait signalé ici.
Le téléchargement vérifie que chaque image se décode, car la taille annoncée par l'API diffère
parfois du fichier servi. Mesures, critères et passage unique inchangés.

## Résultat (passage unique du 24 décembre 2026)

Rapport lancé une seule fois, le 24 décembre à 16 h 21, sur `d10ddfe` (dépôt propre ; script
inchangé depuis `413ed20`), fini en 25 min. Fichier : `results/valeur_ajoutee_peau_isic_inedit.json`.
17 726 dermoscopies retenues, 55 quasi-doublons d'ISIC 2019 ou d'ISIC 2020 retirés, **17 671
évaluées, 1 876 mélanomes**, 14 934 grappes (5 455 images avec patient connu).

| Mesure | P, PanDerm figé (servi) | KP1, ConvNeXt-Tiny réentraîné | P − KP1 [IC 95 %] |
|---|---:|---:|---|
| Fausses alertes pour 100 non-mélanomes, à sensibilité 0,90 | 23,8 | 24,9 | −1,0 [−4,0 ; +1,9] |
| AUROC du mélanome | 0,915 | 0,918 | −0,002 [−0,010 ; +0,006] |

- **Critère 1 non démontré, donc critère 2 non lu.** Ligne du tableau fixé d'avance : **« aucune
  valeur ajoutée démontrée face au modèle classique »**. KP1 ne fait pas mieux que P non plus sur
  ces deux critères.
- L'avantage vu sur DERM12345 (13,8 contre 22,3 fausses alertes) ne se retrouve pas : ici, l'écart
  est de 1 point. L'intervalle de l'AUROC du mélanome est étroit : un avantage de P supérieur à
  +0,006 est exclu sur cette base, alors que DERM12345 laissait espérer +0,017.
- **Sans verdict** : AUROC macro des 7 classes présentes, P 0,896, KP1 0,916, P − KP1 −0,020
  [−0,031 ; −0,011], en faveur du modèle classique.
- **Par collection, sans verdict** :

| Collection | Images | Mélanomes | Fausses alertes P / KP1 | AUROC du mélanome P / KP1 |
|---|---:|---:|---|---|
| 294 (mélanomes et nævus confirmés par histologie) | 4 789 | 1 864 | 60,2 / 67,1 | 0,797 / 0,797 |
| 469 (ISIC-DICM-17K) | 6 590 | 1 859 | 51,8 / 49,3 | 0,818 / 0,845 |
| 482 (IMA++) | 11 989 | 831 | 11,4 / 10,7 | 0,956 / 0,959 |

  Les collections se recoupent : une image peut compter dans plusieurs.
- **Lecture** : sur la peau comme sur la rétine, le modèle de fondation figé ne fait pas mieux
  qu'un modèle classique réentraîné sur les mêmes images. Sur la peau, il ne fait pas moins bien
  pour le mélanome ; le modèle classique classe mieux l'ensemble des classes.
