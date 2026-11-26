# Plan : score de confiance et zone « à revoir »

**Statut : proposé et validé par le tuteur le 26 novembre 2026, avant tout calcul.** Le
tuteur a aussi accepté de laisser de côté la décision par patient (voir « Réserves »).

Aucun chiffre de ce plan n'a été calculé à ce jour. La règle, les mesures et le critère
ci-dessous sont fixés avant le calcul et ne seront pas retouchés après lecture.

## Pourquoi

Point J60 de la feuille de route : « score de confiance calibré ». Ce qui est déjà acquis
(4 novembre) : les probabilités sont bien calibrées (ECE 0,023 sur RFMiD, 0,027 sur ODIR ;
une mise à l'échelle par température n'apporte rien), et les seuils par maladie sont choisis
sur la validation.

Il reste une question : **les cas dont le score est proche du seuil sont-ils ceux où le
modèle se trompe le plus, au point qu'il vaille mieux les signaler « à revoir par un
humain » ?** Ce plan la mesure sur les deux décisions servies, sans apprendre de nouveau
modèle.

## Décisions mesurées

| Décision servie | Seuil (déjà fixé) | Validation (choix de la bande) | Tests externes |
|---|---|---|---|
| Rétine : rétinopathie à adresser, par image (`--dr-screening`) | 0,1238, `results/decision_dr_screening.json` | EyePACS, 998 images | DeepDRiD (2 000 images), Messidor-2 (1 744 images) |
| Peau : mélanome, tête servie P, seuil « sensibilité » | 0,0612, `results/decision_isic2019_panderm.json` | ISIC 2019, validation | MILK10k dermoscopie (5 240 lésions) ; ISIC 2019 test (même source, rapporté à part) |

Les scores sont ceux déjà archivés (`results/confirmation_*.npz`,
`results/panderm_snapshot_*.npz`). Les scores de validation EyePACS sont recalculés à partir
des embeddings archivés. Avant tout calcul, le script vérifie qu'il retrouve le seuil
archivé ; sinon, il s'arrête.

## Règle (fixée)

- **Distance au seuil** : |logit(score) − logit(seuil)|.
- **Bande « à revoir »** : les cas dont la distance est inférieure à une largeur *w*. La largeur
  est choisie **sur la validation** pour qu'une part *k* des images y tombe, avec
  *k* = 5 %, 10 % et 20 %. Elle est ensuite appliquée telle quelle aux tests.
- **Valeur principale : *k* = 10 %.** Les deux autres valeurs sont rapportées sans critère.
- Les cas dans la bande ne sont pas des erreurs, ni des cas écartés en silence : ils sont
  envoyés à un humain.

## Mesures

Sur chaque test, pour chaque *k* :

1. part réelle des cas dans la bande ;
2. sensibilité et spécificité sur les cas **hors bande**, comparées à celles sur **tous** les
   cas (écart apparié) ;
3. nombre de malades dans la bande, et parmi eux, combien la décision actuelle aurait manqués ;
4. à titre descriptif, sans critère : ECE (15 intervalles) et courbe de calibration sur
   chaque test externe. Jusqu'ici, la calibration n'a été mesurée que sur RFMiD et ODIR.

**IC à 95 %** : bootstrap apparié, 1 000 tirages, graine 42, par patient (DeepDRiD,
Messidor-2) ou par lésion (MILK10k). Les tirages où une mesure n'est pas définie sont écartés
et comptés.

## Critère (fixé, *k* = 10 %, pour chaque modalité)

La bande est jugée **utile** pour une modalité si, sur **chacun** de ses tests externes :

- la spécificité hors bande dépasse celle sur tous les cas, avec un IC qui exclut 0 ;
- la sensibilité hors bande ne baisse pas : borne basse de l'écart ≥ −0,01 ;
- la part réelle dans la bande reste entre 5 % et 20 %. Sinon, la bande est déclarée
  « non transposable » à cette base.

Pour la peau, seul MILK10k compte pour le critère. Le test ISIC 2019 est rapporté à côté.

## Conséquence prévue

- **Critère atteint** pour une modalité : ajout dans `predict.py` d'une option désactivée par
  défaut. Elle affiche « score proche du seuil : à revoir par un professionnel », avec la
  largeur *w* de *k* = 10 %. Elle ne bloque jamais et ne change pas la décision affichée,
  comme l'avertissement qualité. La largeur est liée par empreinte à la tête et au seuil
  qui l'ont produite.
- **Critère non atteint** : le README le dit (« la calibration et le seuil suffisent ; aucune
  zone à revoir démontrée »), et rien n'est ajouté.
- Dans les deux cas, le point J60 est coché avec ce résultat.
- **Reste une décision médicale** : quelle part de cas renvoyés à un humain est acceptable
  en pratique. Ce plan donne les chiffres ; il ne fixe pas ce choix.

## Réserves

- Les tests DeepDRiD, Messidor-2 et MILK10k ont déjà été lus pour d'autres questions
  (décision par patient, sous-groupes). La distance au seuil n'y a jamais été regardée.
- La décision rétine est mesurée par image, comme `--dr-screening`. La décision par patient
  (option du 26 novembre) n'est pas couverte : elle demanderait son propre plan.
- Une bande autour du seuil retire surtout des sains proches du seuil. Un gain de
  spécificité est donc attendu ; le critère porte aussi sur la sensibilité et sur la
  stabilité de la part renvoyée, pour ne pas conclure sur ce seul effet.
- Pour la peau, seul le mélanome est mesuré, comme dans les validations J90.

## Exécution prévue (après validation)

Un script sur CPU, `scripts/confidence_band.py`, qui lit les scores archivés et écrit
`results/confidence_band.json` (totaux seulement, rien par image). Il s'accompagne d'un test
sur données synthétiques. Passage unique.
