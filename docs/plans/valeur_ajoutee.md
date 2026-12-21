# Plan : valeur ajoutée face à un modèle classique, sur Jichi

**Statut : base et adaptation validées par Marc le 17 décembre 2026, avant toute lecture des stades
de Jichi image par image.** Complète le [plan Jichi](jichi.md) : mêmes photos, même découpage.

## Pourquoi

Le projet a montré ce que fait son architecture, pas encore ce qu'elle apporte de plus que
l'existant. Deux faits connus obligent à la prudence :

- sur RFMiD, RETFound-Green ne fait **pas démontrablement mieux** qu'un modèle généraliste
  ([+0,008 [−0,015 ; +0,035]](references_simples.md)) ;
- les produits autorisés annoncent des spécificités de 88 à 94 %
  ([contexte](../CONTEXTE.md#les-acteurs-existants)), contre 0,41 à 0,49 par image ici sur trois
  bases.

Question : **pour équiper un nouveau centre avec peu de patients annotés, l'architecture du projet
fait-elle mieux qu'un modèle classique réentraîné sur ces mêmes patients ?**

## Modèles comparés

Tous apprennent sur les mêmes images publiques (RFMiD et EyePACS, comme la tête servie), en
392 pixels, puis reçoivent les mêmes patients du centre.

| | Modèle | Ce qu'il fait des patients du centre |
|---|---|---|
| **V** | Visual Health : RETFound-Green figé et tête servie, inchangés | règle son seuil, n'apprend rien |
| **K1** | classique : ConvNeXt-Tiny préentraîné sur ImageNet, entièrement réentraîné sur les images publiques | règle son seuil |
| **K2** | K1 | poursuit l'apprentissage sur les patients du centre |
| **K3** | généraliste : DINOv2-B figé et tête linéaire | règle son seuil |

Les images EyePACS ne sont pas sur le PC du projet, qui n'en garde que les représentations. L'apprentissage
de K1 et de la tête de K3 se fait donc sur Kaggle, avec **exactement les images de la tête servie** :
1 920 images de RFMiD et les 80 % d'apprentissage d'EyePACS. Les 20 % restants servent seulement à
choisir la meilleure des 10 époques de K1.

K1 et K2 représentent ce qu'une équipe technique ferait sans modèle spécialisé de la rétine.

**Une vraie chance au modèle classique** : K2 a six réglages possibles, taux d'apprentissage 3e-5,
1e-4 ou 3e-4, et 5 ou 15 époques. Le réglage retenu est celui qui donne la meilleure AUROC moyenne
quand on simule l'arrivée dans un centre de 100 patients sur DeepDRiD et sur Messidor-2 (deux tirages
chacune, mesure sur les patients non tirés). Ces bases ont déjà été lues ; **Jichi ne sert jamais à
ce choix**.

## Mesures

Moitié « test » de Jichi, par patient (moyenne par œil, puis maximum des deux yeux), « toute
rétinopathie ». IC à 95 % par bootstrap apparié sur les patients (1 000 tirages, graine 42).

K2 est réentraîné avec 50, 100 et 200 patients tirés dans la moitié « réglage » (10 tirages par
effectif, graines 0 à 9), puis une fois avec toute cette moitié. Pour K2, la mesure est la moyenne
des AUROC des tirages.

### Critère principal

Effectif de référence : **100 patients**. L'écart d'AUROC entre V et **chacun** des trois autres
modèles doit avoir une borne basse > 0.

| Résultat | Ce qu'on pourra écrire |
|---|---|
| V bat K1, K2 et K3 | « avec 100 patients annotés, l'architecture classe mieux que les trois alternatives testées, sur une base externe » |
| V bat K1 et K2, pas K3 | l'avantage vient d'un grand modèle figé, pas de sa spécialisation sur la rétine |
| V ne bat pas K2 | aucune supériorité démontrée face à un modèle classique réentraîné |
| Autre cas | chaque écart est publié, sans conclusion de supériorité |

Seul un écart d'AUROC d'environ 0,02 à 0,03 ou plus a de bonnes chances d'être démontré. Un écart
non démontré ne prouvera donc pas que les modèles se valent.

### Utilité, sans verdict

- **Fausses alertes pour 100 examens, à sensibilité égale (0,90)** pour tous les modèles. Le seuil
  est lu sur la moitié « test », de la même façon pour chacun : c'est une comparaison, pas une
  performance attendue en service.
- **À partir de combien de patients le modèle classique rattrape-t-il V ?** Courbe à 50, 100,
  200 patients et moitié entière.
- **Temps de calcul** pour équiper le centre, sur le même PC sans carte graphique.

## Ce que ce plan ne montrera pas

- **Aucune supériorité sur un produit autorisé** : ces logiciels ne sont pas accessibles ici. Leurs
  chiffres publiés, obtenus sur d'autres patients, ne sont jamais mis en face comme une
  comparaison directe.
- **Aucun gain de temps pour un soignant** : il faudrait des lecteurs et un partenaire.
- Un seul modèle classique est testé, sur une seule base externe, d'un seul hôpital.
- **Le résultat de V sur Jichi sera connu avant l'évaluation de K1, K2 et K3**, car le plan Jichi
  passe en premier. D'où les règles ci-dessus, écrites avant, et un choix de réglages qui
  n'utilise pas Jichi.
- Un résultat favorable devra être confirmé sur une autre base : BRSET, dès que l'accès est obtenu.

## Exécution

1. Commit de ce plan, avant le passage du plan Jichi.
2. Apprentissage de K1 et K3 sur Kaggle, puis choix des réglages de K2 sur le PC. K1, K3 et ces réglages
   sont alors figés par empreinte.
3. Script `scripts/valeur_ajoutee.py` et tests, commités **avant toute évaluation de K1, K2 ou K3
   sur Jichi**.
4. Passage unique, quel que soit le résultat du plan Jichi. Rapport `results/valeur_ajoutee.json`,
   totaux seulement.

| Calcul sur le PC (K1 et K3 exceptés, appris sur Kaggle) | Durée estimée |
|---|---|
| Choix des réglages de K2 (6 réglages, 2 bases, 2 tirages) | 6 h |
| K2 sur Jichi (31 entraînements), puis lecture de la moitié « test » | 6 à 14 h |

Estimations d'après la vitesse mesurée le 17 décembre (0,29 s par image et par passage, en
392 pixels), hors lecture des images.

## Résultat (passage unique du 20 décembre 2026)

Rapport lancé une seule fois, le 20 décembre à 0 h 57, sur `5766390` (dépôt propre, égal à
`origin/main`), après les 32 fichiers de scores. Moitié « test » de Jichi : 1 370 patients, dont 498
avec une rétinopathie. Fichier : `results/valeur_ajoutee.json`.

| Modèle | AUROC [IC 95 %] | Écart V − modèle [IC 95 %] | Fausses alertes pour 100 examens, à sensibilité 0,90 |
|---|---|---|---:|
| V, tête servie (Green figé) | 0,803 [0,777 ; 0,829] | | 37,9 |
| K1, ConvNeXt-Tiny réentraîné sur EyePACS | 0,906 [0,888 ; 0,924] | −0,103 [−0,127 ; −0,081] | 22,2 |
| K2, 50 patients du centre | 0,905 [0,889 ; 0,920] | −0,102 [−0,124 ; −0,081] | 21,7 |
| **K2, 100 patients (référence)** | 0,911 [0,895 ; 0,926] | **−0,108 [−0,131 ; −0,087]** | 20,4 |
| K2, 200 patients | 0,919 [0,904 ; 0,932] | −0,116 [−0,139 ; −0,095] | 17,6 |
| K2, toute la moitié « réglage » | 0,922 [0,905 ; 0,937] | −0,119 [−0,144 ; −0,097] | 16,1 |
| K3, DINOv2-B figé, tête linéaire | 0,810 [0,782 ; 0,835] | −0,006 [−0,026 ; +0,012] | 39,6 |

- **Critère principal non atteint** : V ne bat ni K1, ni K2, ni K3. D'après le tableau fixé
  d'avance, ligne « V ne bat pas K2 » : **aucune supériorité démontrée face à un modèle classique
  réentraîné**. Ici, c'est même l'inverse : K1 et K2 font nettement mieux que V, les intervalles
  des écarts sont entièrement sous zéro.
- **Face à K3, aucune différence démontrée** (intervalle qui contient zéro), ce qui ne prouve pas
  que les deux se valent.
- **Fausses alertes** : à sensibilité égale, V en donne presque deux fois plus que K1 (37,9 contre
  22,2 pour 100 examens). C'est le même point faible que face aux systèmes commerciaux
  ([repères](comparaison_existant.md)).
- **Rattrapage** : la question ne se pose pas dans ce sens. K1, sans aucun patient du centre, fait
  déjà mieux que V. Les tirages de K2 vont de 0,875 à 0,919 d'AUROC à 50 patients, de 0,896 à
  0,922 à 100 et de 0,910 à 0,931 à 200.
- **Temps de calcul** sur le PC sans carte graphique, pour adapter K2 au centre : 7 min avec 50
  patients, 19 min avec 100, 46 min avec 200, 1 h 41 avec toute la moitié « réglage ».
- **Ce que ça ne dit pas** : un seul centre, un seul modèle classique ; V reste le modèle servi,
  dont les résultats sur les autres bases ne changent pas. Le calcul des scores a été suspendu une
  douzaine d'heures par la mise en veille du PC, sans effet sur les scores, écrits d'un bloc et
  vérifiés avant le rapport.
- **Suite** : aucun réglage sur Jichi. Ce résultat oriente la consolidation vers la réduction des
  fausses alertes ; toute piste devra être évaluée sur une base qui n'a pas servi ici (BRSET).

## Ajouts datés

**18 décembre 2026, pendant le choix des réglages de K2, avant tout score sur la moitié « test »
de Jichi** (audit du code) :

- **Variante d'apprentissage, gardée telle quelle jusqu'au rapport.** À chaque époque, le dernier
  lot incomplet est laissé de côté (lots de 16 images, tirés au hasard à chaque époque : au plus
  15 images par époque). Pour K1, la graine est fixée après la construction du réseau. Les réglages
  de K2 ont été choisis avec cette variante ; la changer avant l'étape « scores » ferait entraîner
  K2 autrement. La correction viendra après le rapport, pour les calculs suivants. Le rapport
  reprend cette précision.
- **Durée.** Le choix des réglages prend bien plus que les 6 h prévues (13 essais sur 24 en 13 h ;
  les essais sur Messidor-2 sont plus longs). Les durées réelles d'apprentissage de K2 sont
  données dans le rapport. Le calendrier reste avant J60.
- **Provenance des réglages.** Le calcul a été lancé le 17 décembre à 20 h 02 sur `9ea5360` et a
  fini le 18 à 14 h. Le champ `run` de `results/valeur_ajoutee_reglages.json` indique
  `4c7ef47-dirty`, la révision lue au moment de l'écriture. Entre les deux, `choose_setting` et
  `train` n'ont pas changé ; seuls les contrôles des étapes « scores » et « rapport » et ceux du
  dossier de sortie de K1 ont été ajoutés.
- **Où K3 est appris (écart constaté avant toute mesure, audit du 18 décembre).** Le plan dit la
  tête de K3 apprise sur Kaggle. En fait, Kaggle calcule seulement les représentations DINOv2-B de
  RFMiD et d'EyePACS ; la tête linéaire de K3 est apprise sur le PC, au moment du rapport, avec une
  recette déterministe (`fit_head` : graine 42, 30 époques, taux 1e-3, lots de 16), sur les mêmes
  images que la tête servie (1 920 de RFMiD, 80 % d'apprentissage d'EyePACS, coupe vérifiée). Cette
  variante est gardée. Le rapport enregistre les empreintes des représentations utilisées, des
  annotations de Jichi et du fichier de réglages.

**21 décembre 2026, après le rapport du 20** :

- **Apprentissage corrigé pour les calculs suivants.** La graine est fixée avant la construction du
  réseau, et chaque image est vue une fois par époque, dernier lot incomplet compris (variante
  « v2 », `TRAINING_VARIANT` de `scripts/modele_classique.py`, enregistrée avec K1). Le résultat
  publié ci-dessus reste celui de l'ancienne variante, consignée dans le rapport.
- **Comparaison close.** `scripts/valeur_ajoutee.py` refuse désormais les étapes « reglages » et
  « scores » : les refaire mélangerait les deux variantes. Une nouvelle comparaison demandera un
  nouveau plan, commité avant tout calcul.
